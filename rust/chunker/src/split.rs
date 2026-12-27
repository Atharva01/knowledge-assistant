//! Port of what app/ingest.py `chunk()` does with langchain_text_splitters:
//!   1. MarkdownHeaderTextSplitter(#, ##, ###; strip_headers=False)   -> `header_sections`
//!   2. RecursiveCharacterTextSplitter(separators "\n\n", "\n", " ", ""; keep_separator=True) -> `split_text`
//!   3. the orphan merge (a chunk under MIN_CHUNK is glued to the previous one, a heading with no text to the next one) -> `chunk`
//!   4. the column names of a table cut across chunks are repeated on top of each later piece -> `repeat_table_headers`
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

// ---- step 4: column names on every piece of a cut table ------------------------------------------------------------------------------------

fn is_table_row(line: &str) -> bool {
    strip(line).starts_with('|')
}

/// The `|---|---|` row under a table's column names.
fn is_separator_row(line: &str) -> bool {
    let s = strip(line);
    s.chars().count() > 1 && s.starts_with('|') && s.ends_with('|') && s.contains('-') && s.chars().all(|c| "|-: \t".contains(c))
}

/// Same as repeat_table_headers in app/ingest.py. A piece that would pass `size` with the column names is cut at a line and the rest starts a new chunk.
fn repeat_table_headers(chunks: Vec<Chunk>, size: usize) -> Vec<Chunk> {
    let mut out = Vec::with_capacity(chunks.len());
    let mut todo: Vec<Chunk> = chunks.into_iter().rev().collect(); // a stack: the rest of a cut chunk goes back on top
    let mut head: Vec<String> = Vec::new(); // the open table's rows, from its first row down to and including the separator
    let (mut open, mut sep_seen) = (false, false);
    while let Some(mut c) = todo.pop() {
        let mut lines: Vec<String> = c.text.split('\n').map(str::to_string).collect();
        let lead = lines.iter().take_while(|l| is_table_row(l)).count();
        // a separator row with no row above it in this chunk is the overlap copy of the previous chunk's, not a new table's
        let sep_first = is_separator_row(&lines[0]);
        let has_sep = lines[1..lead.max(1)].iter().any(|l| is_separator_row(l));
        let need = if sep_first && sep_seen { &head[..head.len() - 1] } else { &head[..] }.join("\n"); // the overlap copy already has the separator
        let room = size.saturating_sub(len(&need) + 1);
        if open && lead > 0 && (sep_first || sep_seen != has_sep) && 2 * len(&need) <= size && len(&lines[0]) <= room {
            let (mut used, mut keep) = (0usize, 0usize);
            for (i, x) in lines.iter().enumerate() {
                // how many lines fit under the column names
                if i > 0 && used + 1 + len(x) > room {
                    break;
                }
                used += len(x) + usize::from(i > 0);
                keep = i + 1;
            }
            let mut body = c.text.clone();
            if keep < lines.len() {
                let rest = strip(&lines[keep..].join("\n")).to_string();
                lines.truncate(keep);
                body = strip(&lines.join("\n")).to_string();
                if !rest.is_empty() {
                    todo.push(Chunk { text: rest, headings: c.headings.clone() });
                }
            }
            c.text = format!("{need}\n{body}");
        }
        out.push(c);
        let start = lines.len() - lines.iter().rev().take_while(|l| is_table_row(l)).count();
        if start == lines.len() {
            // the chunk does not end inside a table
            (open, sep_seen) = (false, false);
            head.clear();
            continue;
        }
        let run = &lines[start..];
        let sep_at = run.iter().position(|l| is_separator_row(l));
        let upto = sep_at.map_or(run.len(), |i| i + 1);
        if open && start == 0 && !(sep_seen && sep_at > Some(0)) {
            // the same table goes on
            if !sep_seen {
                head.extend_from_slice(&run[..upto]);
                sep_seen = sep_at.is_some();
            }
        } else {
            // a new table starts here
            head = run[..upto].to_vec();
            sep_seen = sep_at.is_some();
        }
        open = true;
    }
    out
}

// ---- step 3: the whole chunker -------------------------------------------------------------------------------------------------------------

/// Only heading lines: a section with a title and no text of its own. Same as is_heading_only in app/ingest.py.
fn is_heading_only(text: &str) -> bool {
    let mut lines = text.split('\n').map(strip).filter(|l| !l.is_empty()).peekable();
    lines.peek().is_some()
        && lines.all(|l| {
            let n = l.chars().take_while(|&c| c == '#').count();
            (1..=6).contains(&n) && (l.chars().count() == n || l.chars().nth(n) == Some(' '))
        })
}

/// Add a chunk; a tiny one (run-in label, stray line) loses its context, so it is glued to the previous one when that fits.
fn add(merged: &mut Vec<(Chunk, usize)>, text: String, headings: Headings, size: usize, min_chunk: usize) {
    let n = len(&text);
    if n < min_chunk {
        if let Some((last, last_n)) = merged.last_mut() {
            if *last_n + n + 2 <= size {
                last.text.push_str("\n\n"); // quirk: ignores heading boundaries, the previous chunk's headings win
                last.text.push_str(&text);
                *last_n += n + 2;
                return;
            }
        }
    }
    merged.push((Chunk { text, headings }, n));
}

pub fn chunk(md: &str, size: usize, overlap: usize, min_chunk: usize) -> Vec<Chunk> {
    let mut merged: Vec<(Chunk, usize)> = Vec::new(); // each chunk with its length in characters
    let mut title: Option<(String, Headings)> = None; // a heading-only chunk waits here for the text it titles
    for (section, headings) in header_sections(md) {
        for mut text in split_text(&section, &SEPARATORS, size, overlap) {
            if strip(&text).is_empty() {
                continue;
            }
            if let Some((t, t_headings)) = title.take() {
                if len(&t) + len(&text) + 2 <= size {
                    text = format!("{t}\n\n{text}"); // a title belongs to the text after it, not to the table before it
                } else {
                    add(&mut merged, t, t_headings, size, min_chunk);
                }
            }
            if len(&text) < min_chunk && is_heading_only(&text) {
                title = Some((text, headings.clone()));
            } else {
                add(&mut merged, text, headings.clone(), size, min_chunk);
            }
        }
    }
    if let Some((t, t_headings)) = title {
        add(&mut merged, t, t_headings, size, min_chunk);
    }
    repeat_table_headers(merged.into_iter().map(|(c, _)| c).collect(), size)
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
    fn a_cut_table_repeats_its_column_names_on_every_piece() {
        let rows: Vec<String> = (0..200).map(|i| format!("| model{i:03} | 0.{i:03} |")).collect();
        let c = texts(&format!("## Results\n\n| Model | MAP |\n|---|---|\n{}", rows.join("\n")), 1500, 150, 350);
        assert!(c.len() > 2);
        assert!(c[1..].iter().all(|t| t.starts_with("| Model | MAP |\n|---|---|")));
        let short = texts("## R\n\n| Model | MAP |\n|---|---|\n| a | 1 |", 1500, 150, 350);
        assert_eq!(short.len(), 1);
        assert_eq!(short[0].matches("| Model | MAP |").count(), 1);
    }

    #[test]
    fn a_separator_row_copied_by_the_overlap_does_not_hide_the_column_names() {
        let c = vec![
            Chunk { text: "intro\n| H |\n|---|".into(), headings: Default::default() },
            Chunk { text: "|---|\n| a |\n| b |".into(), headings: Default::default() },
        ];
        let c = repeat_table_headers(c, 1500);
        assert_eq!(c[1].text, "| H |\n|---|\n| a |\n| b |");
    }

    #[test]
    fn a_heading_with_no_text_goes_with_the_next_section_not_the_previous() {
        let body = "word ".repeat(100);
        let c = texts(&format!("## A\n\n{body}\n\n## Empty\n\n## Next\n\n{body}"), 1500, 150, 350);
        assert_eq!(c.len(), 2);
        assert!(!c[0].contains("## Empty") && c[1].starts_with("## Empty"));
        assert!(is_heading_only("## A  \n# B") && !is_heading_only("## A\ntext") && !is_heading_only("#tag") && !is_heading_only("####### x") && !is_heading_only(""));
    }

    #[test]
    fn column_names_are_skipped_when_a_single_row_would_not_fit_under_them() {
        let wide = format!("| {} |", "x".repeat(1495));
        let c = vec![
            Chunk { text: "| H |\n|---|".into(), headings: Default::default() },
            Chunk { text: wide.clone(), headings: Default::default() },
        ];
        assert_eq!(repeat_table_headers(c, 1500)[1].text, wide);
    }

    #[test]
    fn separator_rows_are_told_from_empty_rows() {
        assert!(is_separator_row("|---|:--:|") && is_separator_row("  | - | - |  "));
        assert!(!is_separator_row("| | |") && !is_separator_row("|") && !is_separator_row("| a-b |"));
    }

    #[test]
    fn empty_input_gives_nothing() {
        assert!(texts("", 1500, 150, 350).is_empty());
        assert!(texts("\n\n  \n", 1500, 150, 350).is_empty());
    }
}
