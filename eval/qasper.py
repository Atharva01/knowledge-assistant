"""Build a generic RAG eval set from QASPER (CC BY 4.0, questions over NLP papers). No embedding or LLM call is made here.

  python -m eval.qasper pick  --data qasper-dev-v0.3.json   # choose papers + questions, download the arXiv PDFs
  python -m eval.qasper label                               # parse + chunk the PDFs like ingest does, label the chunks, print a report

Writes eval/qasper.jsonl (answerable: q, source, answer_contains, reference, evidence) and
eval/qasper_unanswerable.jsonl (the paper has no answer: the agent must say so).

QASPER evidence is the paper's own text with citations and table refs replaced by BIBREF19 / TABREF19, so it cannot be
matched as an exact string against a PDF parse. A chunk counts as holding the evidence when at least HIT of the
evidence's 4-word shingles occur in it; `answer_contains` is then the longest run of words they share, copied verbatim
from the chunk, which is the format eval/run.py already reads.
"""
import argparse
import json
import random
import re
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "data" / "qasper"  # data/ is not committed
OUT = Path(__file__).with_name("qasper.jsonl")
OUT_UNANSWERABLE = Path(__file__).with_name("qasper_unanswerable.jsonl")
PAPERS, PER_PAPER, SEED, EXTRA_UNANSWERABLE = 25, 6, 0, 16  # extra papers that only add one unanswerable question each
HIT, SHINGLE = 0.5, 4
PLACEHOLDER = re.compile(r"\b(?:BIBREF|TABREF|FIGREF|SECREF)\d+\b")
WORDS = re.compile(r"[a-z0-9]+")


def norm(s: str) -> str:  # same as eval/run.py
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).lower()


def words(text: str) -> list[str]:
    return WORDS.findall(norm(PLACEHOLDER.sub(" ", text)))


def shingles(ws: list[str]) -> set[tuple[str, ...]]:
    return {tuple(ws[i:i + SHINGLE]) for i in range(len(ws) - SHINGLE + 1)}


def first_answer(q: dict) -> dict | None:
    """The first annotator who gave an answer that is not 'unanswerable'; None if nobody did."""
    for a in q["answers"]:
        if not a["answer"]["unanswerable"]:
            return a["answer"]
    return None


def evidence_of(ans: dict) -> list[str]:
    """Paragraph evidence only: figures and tables ('FLOAT SELECTED') are not text a chunk can contain."""
    return [e for e in ans["evidence"] if e.strip() and not e.startswith("FLOAT SELECTED") and len(words(e)) >= SHINGLE]


def reference(ans: dict) -> str:
    if ans["yes_no"] is not None:
        return "Yes" if ans["yes_no"] else "No"
    return ans["free_form_answer"] or "; ".join(ans["extractive_spans"])


def pick(data_file: Path) -> None:
    data = json.loads(data_file.read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    cands = []
    for pid, p in data.items():
        good = [q for q in p["qas"] if (a := first_answer(q)) and evidence_of(a) and reference(a).strip()]
        dead = [q for q in p["qas"] if all(a["answer"]["unanswerable"] for a in q["answers"])]
        if len(good) >= PER_PAPER:
            cands.append((pid, good, dead))
    rng.shuffle(cands)
    cands.sort(key=lambda c: not c[2])  # papers that have an unanswerable question first, so the set contains some
    chosen = cands[:PAPERS]
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "pdfs").mkdir(exist_ok=True)
    rows = []
    for pid, good, dead in chosen:
        for q in rng.sample(good, PER_PAPER):
            a = first_answer(q) or {}
            rows.append({"id": q["question_id"], "q": q["question"], "source": f"{pid}.pdf", "reference": reference(a), "evidence": evidence_of(a),
                         "unanswerable": False, "title": data[pid]["title"]})
        for q in dead[:1]:
            rows.append({"id": q["question_id"], "q": q["question"], "source": f"{pid}.pdf", "reference": "", "evidence": [], "unanswerable": True,
                         "title": data[pid]["title"]})
    taken = {pid for pid, _, _ in chosen}
    spare = [(pid, [q for q in p["qas"] if all(a["answer"]["unanswerable"] for a in q["answers"])]) for pid, p in data.items() if pid not in taken]
    spare = [(pid, dead) for pid, dead in spare if dead]
    rng.shuffle(spare)
    for pid, dead in spare[:EXTRA_UNANSWERABLE]:
        rows.append({"id": dead[0]["question_id"], "q": dead[0]["question"], "source": f"{pid}.pdf", "reference": "", "evidence": [], "unanswerable": True,
                     "title": data[pid]["title"]})
    (WORK / "picked.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    ids = sorted({r["source"][:-4] for r in rows})
    def fetch(pid: str) -> None:
        dest = WORK / "pdfs" / f"{pid}.pdf"
        if dest.exists():
            return
        req = urllib.request.Request(f"https://arxiv.org/pdf/{pid}", headers={"User-Agent": "rag-eval-sampler"})
        try:
            blob = urllib.request.urlopen(req, timeout=60).read()
        except OSError as e:  # HTTP 404 (withdrawn paper), a timeout, a reset: rerun to retry, the paper's questions are dropped below
            print(f"skipped {pid}: {e}", flush=True)
            return
        if not blob.startswith(b"%PDF"):
            raise SystemExit(f"{pid}: arXiv did not return a PDF")
        dest.write_bytes(blob)
        print(f"downloaded {pid}", flush=True)
        time.sleep(2)  # ponytail: 3 workers each pausing 2 s; arXiv asks automated clients to go slowly, so keep the pool small

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, ids))
    rows = [r for r in rows if (WORK / "pdfs" / r["source"]).exists()]
    (WORK / "picked.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    n_dead = sum(r["unanswerable"] for r in rows)
    print(f"{len({r['source'] for r in rows})} papers, {len(rows) - n_dead} answerable and {n_dead} unanswerable questions -> {WORK / 'picked.json'}")


def longest_shared_run(ev: list[str], chunk: list[str]) -> list[str]:
    best: list[str] = []
    pos: dict[str, list[int]] = {}
    for j, w in enumerate(chunk):
        pos.setdefault(w, []).append(j)
    for i in range(len(ev)):
        for j in pos.get(ev[i], []):
            k = 0
            while i + k < len(ev) and j + k < len(chunk) and ev[i + k] == chunk[j + k]:
                k += 1
            if k > len(best):
                best = ev[i:i + k]
    return best


def label() -> None:
    from app import ingest  # imported here so `pick` needs no app settings

    rows = json.loads((WORK / "picked.json").read_text(encoding="utf-8"))
    (WORK / "md").mkdir(exist_ok=True)
    chunks: dict[str, list[str]] = {}
    for src in sorted({r["source"] for r in rows}):
        md_file = WORK / "md" / f"{src[:-4]}.md"
        if not md_file.exists():
            md_file.write_text(ingest.convert(WORK / "pdfs" / src), encoding="utf-8")
            print("parsed", src, flush=True)
        chunks[src] = [c.page_content for c in ingest.chunk(md_file.read_text(encoding="utf-8"))]
    answerable, unanswerable, unmatched, scores = [], [], [], []
    for r in rows:
        if r["unanswerable"]:
            unanswerable.append({"q": r["q"], "source": r["source"], "id": r["id"]})
            continue
        best = (0.0, "", [], "")  # score, chunk text, shared run, the evidence paragraph that matched
        for text in chunks[r["source"]]:
            cw = words(text)
            cs = shingles(cw)
            for ev in r["evidence"]:
                ew = words(ev)
                es = shingles(ew)
                s = len(es & cs) / len(es)
                if s > best[0]:
                    best = (s, text, longest_shared_run(ew, cw), ev)
        scores.append(best[0])
        if best[0] < HIT or len(best[2]) < SHINGLE:
            unmatched.append((best[0], r))
            continue
        pattern = r"\W+".join(re.escape(w) for w in best[2])
        snippet = re.search(pattern, norm(best[1]))
        assert snippet, "the shared run must occur in the normalised chunk"
        answerable.append({"q": r["q"], "source": r["source"], "answer_contains": [snippet.group(0)], "reference": r["reference"],
                           "evidence": r["evidence"], "matched": best[3], "id": r["id"], "score": round(best[0], 2)})
    OUT.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in answerable), encoding="utf-8")
    OUT_UNANSWERABLE.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in unanswerable), encoding="utf-8")
    total = len(answerable) + len(unmatched)
    print(f"\n{len(answerable)}/{total} answerable questions have a chunk with >= {HIT:.0%} of the evidence ({len(unanswerable)} unanswerable kept)")
    for lo, hi in [(0, .25), (.25, .5), (.5, .75), (.75, .9), (.9, 1.01)]:
        print(f"  best-chunk score {lo:.2f}-{min(hi, 1):.2f}: {sum(lo <= s < hi for s in scores)}")
    weak = sorted((x for x in answerable if x["score"] < 0.75), key=lambda x: x["score"])
    lines = [f"[{x['source']}, score {x['score']}] {x['q']}\n    matched evidence: {x['matched'][:200]!r}\n"
             f"    snippet in chunk: {x['answer_contains'][0][:200]!r}" for x in weak]
    (WORK / "borderline.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print(f"\n{len(lines)} labels scored below 0.75: read them in {WORK / 'borderline.txt'}")
    print("\nUnmatched:")
    for s, r in unmatched:
        print(f"- [{r['source']}, best {s:.2f}] {r['q']}\n    evidence: {r['evidence'][0][:160]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pick", "label"])
    ap.add_argument("--data", type=Path)
    args = ap.parse_args()
    if args.step == "pick":
        pick(args.data)
    else:
        label()
