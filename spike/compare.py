"""Is docling.rs's markdown as good as Python Docling's?   python spike/compare.py     (after run_bench.py has written spike/md/*)

Python Docling is the reference; every number says how much of it docling.rs reproduces.
  heading recall / precision / F1   normalised heading texts (case, numbering and punctuation ignored)
  level agreement                   of the matched headings, how many have the same # depth
  tables                            markdown table blocks per engine, and token F1 over their cells
  text F1                           word-multiset F1 of the whole cleaned text (order ignored)
  length ratio                      rs characters / py characters (far from 1.0 means lost or duplicated text)
  references                        is a References / Bibliography heading found (the app drops those chunks), and how long is it
  gold strings                      the strings eval/qa.jsonl needs to find in a chunk: how many does each engine's markdown contain.
                                    This is the cheapest direct test of 'can retrieval still answer', before any embedding."""
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.ingest import clean_markdown  # noqa: E402  (the same cleanup the app applies before chunking)

MD = Path(__file__).parent / (os.environ.get("SPIKE_MD") or "md")  # SPIKE_MD=md_smoke for the smoke test
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).lower()


def norm_heading(s: str) -> str:
    s = norm_text(s)
    s = re.sub(r"^(?:[ivx]+\.|\d+(?:\.\d+)*\.?|[a-z]\.)\s+", "", s)  # "3.2 Method", "II. Related work", "A. Setup"
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def read(engine: str, stem: str) -> str | None:
    p = MD / engine / f"{stem}.md"
    return clean_markdown(p.read_text(encoding="utf-8")) if p.exists() else None


def headings(md: str) -> list[tuple[int, str]]:
    return [(len(m[1]), norm_heading(m[2])) for line in md.splitlines() if (m := HEADING.match(line))]


def table_blocks(md: str) -> list[list[str]]:
    blocks, cur = [], []
    for line in md.splitlines():
        if line.lstrip().startswith("|"):
            cur.append(line)
        elif cur:
            blocks.append(cur)
            cur = []
    return blocks + ([cur] if cur else [])


def words(s: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", norm_text(s)))


def f1(ref: Counter, hyp: Counter) -> float:
    overlap = sum((ref & hyp).values())
    if not ref or not hyp or not overlap:
        return 0.0
    p, r = overlap / sum(hyp.values()), overlap / sum(ref.values())
    return 2 * p * r / (p + r)


def references_chars(md: str) -> int | None:
    lines = md.splitlines()
    for i, line in enumerate(lines):
        if (m := HEADING.match(line)) and norm_heading(m[2]) in {"references", "bibliography"}:
            return len("\n".join(lines[i + 1:]))
    return None


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def main() -> None:
    stems = sorted({p.stem for p in (MD / "docling").glob("*.md")} & {p.stem for p in (MD / "docling_rs").glob("*.md")})
    if not stems:
        sys.exit("no markdown from both engines: run spike/run_bench.py first")
    gold = [json.loads(line) for line in (ROOT / "eval/qa.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    print("| document | headings py / rs | heading recall | precision | level agree | tables py / rs "
          "| table F1 | text F1 | length rs/py | references py / rs |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    sums = Counter()
    for stem in stems:
        py, rs = read("docling", stem), read("docling_rs", stem)
        hp, hr = headings(py), headings(rs)
        ref_set, hyp_set = {t for _, t in hp if t}, {t for _, t in hr if t}
        rec = len(ref_set & hyp_set) / len(ref_set) if ref_set else 1.0
        prec = len(ref_set & hyp_set) / len(hyp_set) if hyp_set else 1.0
        level_py = {t: lv for lv, t in hp}
        matched = [t for _, t in hr if t in level_py]
        agree = sum(1 for lv, t in hr if t in level_py and level_py[t] == lv) / len(matched) if matched else 1.0
        tp, tr = table_blocks(py), table_blocks(rs)
        tf1 = f1(words("\n".join("\n".join(b) for b in tp)), words("\n".join("\n".join(b) for b in tr))) if tp or tr else 1.0
        text = f1(words(py), words(rs))
        refs = (references_chars(py), references_chars(rs))
        print(f"| {stem[:34]} | {len(hp)} / {len(hr)} | {pct(rec)} | {pct(prec)} | {pct(agree)} | {len(tp)} / {len(tr)} | {pct(tf1)} | {pct(text)} | "
              f"{len(rs) / len(py):.2f} | {refs[0] if refs[0] is not None else '-'} / {refs[1] if refs[1] is not None else '-'} |")
        for k, v in (("rec", rec), ("prec", prec), ("agree", agree), ("tf1", tf1), ("text", text)):
            sums[k] += v
    n = len(stems)
    print(f"\nMean over {n} documents: heading recall {pct(sums['rec'] / n)}, precision {pct(sums['prec'] / n)}, level agreement {pct(sums['agree'] / n)}, "
          f"table F1 {pct(sums['tf1'] / n)}, text F1 {pct(sums['text'] / n)}\n")

    print("## Gold strings from eval/qa.jsonl present in the markdown\n")
    print("| source | questions | py has all | rs has all | rs lost (py had) | rs gained |")
    print("|---|---|---|---|---|---|")
    tot = Counter()
    for stem in stems:
        rows = [r for r in gold if Path(r["source"]).stem == stem]
        if not rows:
            continue
        py, rs = norm_text(read("docling", stem)), norm_text(read("docling_rs", stem))
        has = lambda md, r: all(norm_text(a) in md for a in r["answer_contains"])  # noqa: E731
        both_py = [has(py, r) for r in rows]
        both_rs = [has(rs, r) for r in rows]
        lost = [r["q"] for r, a, b in zip(rows, both_py, both_rs, strict=True) if a and not b]
        gained = sum(1 for a, b in zip(both_py, both_rs, strict=True) if b and not a)
        print(f"| {stem[:34]} | {len(rows)} | {sum(both_py)} | {sum(both_rs)} | {len(lost)} | {gained} |")
        tot.update(q=len(rows), py=sum(both_py), rs=sum(both_rs))
        for q in lost:
            print(f"|  | lost: {q[:90]} | | | | |")
    if tot["q"]:
        print(f"\nAll gold questions: Python Docling keeps the answer text for {tot['py']}/{tot['q']}, docling.rs for {tot['rs']}/{tot['q']}.")


if __name__ == "__main__":
    main()
