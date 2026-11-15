//! Port of what app/ingest.py `chunk()` does with langchain_text_splitters:
//!   1. MarkdownHeaderTextSplitter(#, ##, ###; strip_headers=False)   -> `header_sections`
//!   2. RecursiveCharacterTextSplitter(separators "\n\n", "\n", " ", ""; keep_separator=True) -> `split_text`
//!   3. the orphan merge (a chunk under MIN_CHUNK is glued to the previous one) -> `chunk`
//! The output must equal the Python one chunk for chunk (tests/test_chunker_rust.py checks that), so quirks are kept on purpose and marked "quirk".

use std::collections::VecDeque;
use unicode_general_category::{get_general_category, GeneralCategory as Cat};

/// h1, h2, h3 of the section a chunk belongs to. Some("") is a bare "#" line and is not the same as None.
pub type Headings = [Option<String>; 3];

pub struct Chunk {
    pub text: String,
    pub headings: Headings,
}

const SEPARATORS: [&str; 4] = ["\n\n", "\n", " ", ""];
const HEADERS: [&str; 3] = ["###", "##", "#"]; // longest first, as the Python splitter sorts them

fn len(s: &str) -> usize {
    s.chars().count() // Python's len(): code points, not bytes
}

/// Python's str.isspace(). Rust's is_whitespace() misses \x1c-\x1f.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// Python's str.isprintable(): false for control, format, surrogate, private-use, unassigned and every separator except the plain space.
fn is_printable(c: char) -> bool {
    c == ' '
        || !matches!(
            get_general_category(c),
            Cat::Control
                | Cat::Format
                | Cat::Surrogate
                | Cat::PrivateUse
                | Cat::Unassigned
                | Cat::LineSeparator
                | Cat::ParagraphSeparator
                | Cat::SpaceSeparator
        )
}

fn depth(h: &Headings) -> usize {
    h.iter().flatten().count() // len() of the Python metadata dict
}

// ---- step 1: split by heading --------------------------------------------------------------------------------------------------------------

fn flush(out: &mut Vec<(String, Headings)>, lines: &mut Vec<String>, meta: &Headings) {
    if !lines.is_empty() {
        out.push((lines.join("\n"), meta.clone()));
        lines.clear();
    }
}

fn header_sections(text: &str) -> Vec<(String, Headings)> {
    let mut lines_meta: Vec<(String, Headings)> = Vec::new();
    let mut content: Vec<String> = Vec::new();
    let mut current: Headings = Default::default();
    let mut initial: Headings = Default::default();
    let (mut in_code, mut fence) = (false, "");

    for raw in text.split('\n') {
        // quirk: every line is stripped and loses its non-printable characters (NBSP, zero-width, tabs...), code blocks included
        let line: String = strip(raw).chars().filter(|&c| is_printable(c)).collect();

        if !in_code {
            if line.starts_with("```") && line.matches("```").count() == 1 {
                (in_code, fence) = (true, "```");
            } else if line.starts_with("~~~") {
                (in_code, fence) = (true, "~~~");
            }
        } else if line.starts_with(fence) {
            (in_code, fence) = (false, "");
        }
        if in_code {
            content.push(line); // quirk: a code line skips the `current = initial` update below, and blank code lines are kept
            continue;
        }

        let header = HEADERS.iter().find(|sep| line.starts_with(**sep) && (line.len() == sep.len() || line[sep.len()..].starts_with(' ')));
        if let Some(sep) = header {
            let level = sep.len();
            for h in &mut initial[level - 1..] {
                *h = None; // a new header ends every header of the same or lower level
            }
            initial[level - 1] = Some(strip(&line[sep.len()..]).to_string());
            flush(&mut lines_meta, &mut content, &current);
            content.push(line); // strip_headers=False: the header line stays in the text
        } else if !line.is_empty() {
            content.push(line);
        } else {
            flush(&mut lines_meta, &mut content, &current);
        }
        current = initial.clone();
    }
    flush(&mut lines_meta, &mut content, &current);

    // aggregate: lines with the same headings join into one section; a header line followed by a deeper one takes the deeper headings
    let mut agg: Vec<(String, Headings)> = Vec::new();
    for (text, meta) in lines_meta {
        if let Some(last) = agg.last_mut() {
            let ends_with_header = last.0.rsplit('\n').next().and_then(|l| l.chars().next()) == Some('#');
            if last.1 == meta || (depth(&last.1) < depth(&meta) && ends_with_header) {
                last.0.push_str("  \n");
                last.0.push_str(&text);
                last.1 = meta;
                continue;
            }
        }
        agg.push((text, meta));
    }
    agg
}

// ---- step 2: split by size -----------------------------------------------------------------------------------------------------------------

/// Join pieces into chunks of at most `size` characters, each starting with up to `overlap` characters of the previous one (keep_separator=True, so no joiner).
fn merge_splits(splits: &[&str], size: usize, overlap: usize) -> Vec<String> {
    let finish = |cur: &VecDeque<(&str, usize)>| {
        let joined: String = cur.iter().map(|(s, _)| *s).collect();
        let joined = strip(&joined);
        (!joined.is_empty()).then(|| joined.to_string())
    };
    let mut docs = Vec::new();
    let mut cur: VecDeque<(&str, usize)> = VecDeque::new();
    let mut total = 0usize;
    for &piece in splits {
        let n = len(piece);
        if total + n > size && !cur.is_empty() {
            docs.extend(finish(&cur));
            while total > overlap || (total + n > size && total > 0) {
                let Some((_, first)) = cur.pop_front() else { break };
                total = total.saturating_sub(first);
            }
        }
        cur.push_back((piece, n));
        total += n;
    }
    docs.extend(finish(&cur));
    docs
}

/// `text` cut before every `sep`, the separator staying at the start of the piece that follows it (keep_separator="start"). "" cuts into characters.
fn split_keep_start<'a>(text: &'a str, sep: &str) -> Vec<&'a str> {
    let starts: Vec<usize> = if sep.is_empty() {
        text.char_indices().map(|(i, _)| i).collect()
    } else {
        text.match_indices(sep).map(|(i, _)| i).collect()
    };
    let mut pieces = Vec::with_capacity(starts.len() + 1);
    let mut from = 0;
    for &at in &starts {
        pieces.push(&text[from..at]);
        from = at;
    }
    pieces.push(&text[from..]);
    pieces.retain(|p| !p.is_empty());
    pieces
}

fn split_text(text: &str, separators: &[&str], size: usize, overlap: usize) -> Vec<String> {
    // the first separator that occurs in the text wins; "" always does
    let (i, sep) = separators.iter().enumerate().find(|(_, s)| s.is_empty() || text.contains(**s)).unwrap_or((separators.len() - 1, &""));
    let finer = if sep.is_empty() { &[][..] } else { &separators[i + 1..] };

    let mut out = Vec::new();
    let mut good: Vec<&str> = Vec::new();
    for piece in split_keep_start(text, sep) {
        if len(piece) < size {
            good.push(piece);
            continue;
        }
        out.extend(merge_splits(&good, size, overlap));
        good.clear();
        if finer.is_empty() {
            out.push(piece.to_string()); // quirk: nothing left to split on, so the piece stays oversize (and unstripped)
        } else {
            out.extend(split_text(piece, finer, size, overlap));
        }
    }
    out.extend(merge_splits(&good, size, overlap));
    out
}

// ---- step 3: the whole chunker -------------------------------------------------------------------------------------------------------------

pub fn chunk(md: &str, size: usize, overlap: usize, min_chunk: usize) -> Vec<Chunk> {
    let mut merged: Vec<(Chunk, usize)> = Vec::new(); // each chunk with its length in characters
    for (section, headings) in header_sections(md) {
        for text in split_text(&section, &SEPARATORS, size, overlap) {
            if strip(&text).is_empty() {
                continue;
            }
            let n = len(&text);
            if n < min_chunk {
                // orphan: a tiny chunk (run-in label, stray line) loses its context, so glue it to the previous one
                if let Some((last, last_n)) = merged.last_mut() {
                    if *last_n + n + 2 <= size {
                        last.text.push_str("\n\n"); // quirk: ignores heading boundaries, the previous chunk's headings win
                        last.text.push_str(&text);
                        *last_n += n + 2;
                        continue;
                    }
                }
            }
            merged.push((Chunk { text, headings: headings.clone() }, n));
        }
    }
    merged.into_iter().map(|(c, _)| c).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(md: &str, size: usize, overlap: usize, min: usize) -> Vec<String> {
        chunk(md, size, overlap, min).into_iter().map(|c| c.text).collect()
    }

    #[test]
    fn headings_follow_the_nesting() {
        let c = chunk("# A\n\ntext a\n\n## B\n\ntext b\n\n# C\n\ntext c", 1500, 150, 0);
        let h: Vec<_> = c.iter().map(|c| c.headings.clone()).collect();
        assert_eq!(h[0], [Some("A".into()), None, None]);
        assert_eq!(h[1], [Some("A".into()), Some("B".into()), None]);
        assert_eq!(h[2], [Some("C".into()), None, None]); // a new h1 forgets the old h2
    }

    #[test]
    fn long_text_is_cut_at_words_with_overlap() {
        let c = texts(&"word ".repeat(1000), 100, 20, 0);
        assert!(c.len() > 40 && c.iter().all(|c| len(c) <= 100));
        assert!(c[1].starts_with("word")); // the overlap carries whole words over
    }

    #[test]
    fn orphans_are_glued_to_the_previous_chunk() {
        // two sections: the second is 11 characters, under the minimum of 30, so it joins the first
        let c = texts("# A\n\nA long enough paragraph to stand alone, said the author.\n\n# B\n\nTiny.", 1500, 150, 30);
        assert_eq!(c, ["# A  \nA long enough paragraph to stand alone, said the author.\n\n# B  \nTiny."]);
        assert_eq!(texts("# A\n\nA long enough paragraph to stand alone, said the author.\n\n# B\n\nTiny.", 1500, 150, 5).len(), 2);
    }

    #[test]
    fn code_lines_and_unicode_are_counted_like_python() {
        assert_eq!(len("ﬁ\u{1F600}"), 2);
        assert!(is_space('\u{1c}') && !is_printable('\u{a0}') && !is_printable('\u{200b}') && is_printable('é'));
        let c = texts("```\n  indented\n\n  code\n```", 1500, 150, 0);
        assert_eq!(c, ["```\nindented\n\ncode\n```"]);
    }

    #[test]
    fn empty_input_gives_nothing() {
        assert!(texts("", 1500, 150, 350).is_empty());
        assert!(texts("\n\n  \n", 1500, 150, 350).is_empty());
    }
}
