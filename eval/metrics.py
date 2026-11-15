"""Citation metrics for answers that cite numbered passages like [1] (the one-shot path, app/inference.py).

claim            a sentence of the answer that carries at least one citation
citation         one [n] on a claim
hallucinated     n is not a passage the model was shown
accurate         the judge says passage n supports the claim
grounded claim   at least one of its (existing) citations is accurate"""
import re
from collections.abc import Callable
from statistics import mean

CITE = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")  # [1]  [1, 2]  [1-3]  [1,3-5]; [1][2] is two matches
NUMBERS = re.compile(r"(\d+)(?:\s*[\-–]\s*(\d+))?")  # one number or a range inside a bracket
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def claims(text: str) -> list[tuple[str, list[int]]]:
    """(sentence without its markers, [cited numbers]) for every sentence that cites something; ranges like [1-3] are expanded."""
    out = []
    for sentence in SENTENCE.split(text):
        numbers = list(dict.fromkeys(  # a number cited twice in a sentence counts once
            n for group in CITE.findall(sentence) for lo, hi in NUMBERS.findall(group) for n in range(int(lo), int(hi or lo) + 1)))
        if numbers:
            out.append((re.sub(r"\s+([.!?])", r"\1", CITE.sub("", sentence)).strip(), numbers))  # "x [1]." -> "x."
    return out


def score(text: str, passages: list[str], judge: Callable[[str, str], str]) -> dict:
    """Counts for one answer; `passages[0]` is [1]. Add the counts of many answers, then call rates()."""
    c = {"claims": 0, "grounded": 0, "citations": 0, "accurate": 0, "hallucinated": 0, "partial": 0}
    c["uncited_sentences"] = sum(1 for s in SENTENCE.split(text) if s.strip() and not CITE.search(s))
    for claim, numbers in claims(text):
        c["claims"] += 1
        verdicts = []
        for n in numbers:
            c["citations"] += 1
            if not 1 <= n <= len(passages):
                c["hallucinated"] += 1
                continue
            verdicts.append(judge(claim, passages[n - 1]))
        c["accurate"] += verdicts.count("supported")
        c["partial"] += verdicts.count("partial")
        c["grounded"] += "supported" in verdicts
    return c


def rates(counts: dict) -> dict:
    """The three headline numbers (None when there was nothing to measure)."""
    def ratio(a: int, b: int) -> float | None:
        return a / b if b else None

    return {
        "groundedness_rate": ratio(counts["grounded"], counts["claims"]),
        "citation_accuracy": ratio(counts["accurate"], counts["citations"] - counts["hallucinated"]),
        "hallucinated_citation_rate": ratio(counts["hallucinated"], counts["citations"]),
    }


def total(parts: list[dict]) -> dict:
    return {k: sum(p[k] for p in parts) for k in parts[0]}


def band(values: list[float | None]) -> dict:
    """Mean and spread over repeated runs: a change smaller than the spread is noise."""
    xs = [v for v in values if v is not None]
    return {"mean": mean(xs), "min": min(xs), "max": max(xs)} if xs else {"mean": None, "min": None, "max": None}
