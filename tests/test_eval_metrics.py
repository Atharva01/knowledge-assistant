import json

import pytest

from eval import gate
from eval.judge import fake_judge, parse_verdict
from eval.metrics import band, claims, rates, score, total

PASSAGES = ["The model reaches 91 percent accuracy on the test set.", "Training used 8 GPUs for two days."]


def test_claims_keep_only_sentences_with_citations():
    text = "Accuracy is 91 percent [1]. It was trained on GPUs [2][1]. Nothing cited here."
    assert claims(text) == [("Accuracy is 91 percent.", [1]), ("It was trained on GPUs.", [2, 1])]


def test_claims_read_lists_ranges_and_adjacent_brackets():
    text = "A [1, 2]. B [1-3]. C [1][2]. D [1–3, 5]. E [2][2]. F has none."
    assert claims(text) == [("A.", [1, 2]), ("B.", [1, 2, 3]), ("C.", [1, 2]), ("D.", [1, 2, 3, 5]), ("E.", [2])]


def test_score_counts_uncited_sentences():
    assert score("Cited [1]. Not cited. Also not.", PASSAGES, fake_judge)["uncited_sentences"] == 2


def test_score_counts_supported_unsupported_and_hallucinated():
    text = "The model reaches 91 percent accuracy [1]. It used a quantum computer [2]. Something else entirely [7]. Free text."
    c = score(text, PASSAGES, fake_judge)
    assert (c["claims"], c["citations"], c["accurate"], c["hallucinated"], c["grounded"], c["uncited_sentences"]) == (3, 3, 1, 1, 1, 1)
    r = rates(c)
    assert r["groundedness_rate"] == pytest.approx(1 / 3)
    assert r["citation_accuracy"] == pytest.approx(1 / 2)  # [7] is not judged: it does not exist
    assert r["hallucinated_citation_rate"] == pytest.approx(1 / 3)


def test_rates_with_nothing_to_measure_are_none():
    assert rates(total([score("No citations at all.", PASSAGES, fake_judge)])) == {
        "groundedness_rate": None, "citation_accuracy": None, "hallucinated_citation_rate": None}


def test_judge_verdict_parsing_never_flatters():
    assert parse_verdict("Supported.") == "supported" and parse_verdict("I think: PARTIAL") == "partial"
    assert parse_verdict("hmm, not sure") == "unsupported"


def test_band_is_the_spread_of_repeats():
    assert band([0.8, 0.9, None, 0.7]) == {"mean": pytest.approx(0.8), "min": 0.7, "max": 0.9}
    assert band([None]) == {"mean": None, "min": None, "max": None}


GOOD = {"metrics": {"groundedness_rate": {"mean": 0.9, "min": 0.88, "max": 0.92}, "citation_accuracy": {"mean": 0.85, "min": 0.83, "max": 0.87},
                    "hallucinated_citation_rate": {"mean": 0.01, "min": 0.0, "max": 0.02}}}
LIMITS = {"limits": {"groundedness_rate": 0.8, "citation_accuracy": 0.8, "hallucinated_citation_rate": 0.05}}


def test_gate_passes_a_good_report_and_blocks_a_degraded_one():
    assert gate.check(GOOD, LIMITS) == []
    bad = json.loads(json.dumps(GOOD))
    bad["metrics"]["groundedness_rate"] = {"mean": 0.7, "min": 0.65, "max": 0.75}
    bad["metrics"]["hallucinated_citation_rate"] = {"mean": 0.1, "min": 0.08, "max": 0.12}
    failures = gate.check(bad, LIMITS)
    assert len(failures) == 2 and "groundedness_rate" in failures[0]


def test_gate_skips_unset_limits_and_judges_the_pessimistic_edge():
    assert gate.check(GOOD, {"limits": {"groundedness_rate": None}}) == []
    edge = {"metrics": {"groundedness_rate": {"mean": 0.82, "min": 0.79, "max": 0.85}}}
    assert gate.check(edge, {"limits": {"groundedness_rate": 0.8}})  # the pessimistic edge (0.79) is below the limit: fails


def test_record_writes_pessimistic_edges_with_a_date_and_source():
    rec = gate.record(GOOD, "eval/report.json")
    assert rec["report"] == "eval/report.json" and rec["recorded"]
    assert rec["limits"] == {"groundedness_rate": 0.88, "citation_accuracy": 0.83, "hallucinated_citation_rate": 0.02}


def test_a_report_passes_the_limits_recorded_from_itself_but_a_worse_one_fails():
    assert gate.check(GOOD, gate.record(GOOD, "r.json")) == []
    worse = json.loads(json.dumps(GOOD))
    worse["metrics"]["groundedness_rate"] = {"mean": 0.7, "min": 0.65, "max": 0.75}
    assert gate.check(worse, gate.record(GOOD, "r.json"))
