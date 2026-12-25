import json
from types import SimpleNamespace

import httpx

from eval import qasper_run


def test_a_flagged_passage_is_isolated_and_scored_last():
    def reply(request):
        passages = [p["text"] for p in json.loads(request.content)["passages"]]
        if "bad" in passages:
            return httpx.Response(422, json={"error": {"message": "input rejected by content safety screening"}})
        return httpx.Response(200, json={"rankings": [{"index": i, "logit": float(len(t))} for i, t in enumerate(passages)], "usage": {"total_tokens": 1}})

    fake = SimpleNamespace(_model="m", _client=httpx.Client(transport=httpx.MockTransport(reply)))
    candidates = [SimpleNamespace(text=t) for t in ("aa", "bad", "aaaa", "a")]
    qasper_run.COUNT.clear()
    order = qasper_run.splitting_order(fake, "q", candidates)
    assert [i for i, _ in order] == [2, 0, 3, 1] and qasper_run.COUNT["passages_flagged"] == 1


def test_the_library_holds_the_distractor_papers_too():
    answerable = {json.loads(line)["source"] for line in qasper_run.QA.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert len(qasper_run.papers()) == 40 and answerable < set(qasper_run.papers())


def test_progress_file_resumes_per_question(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"scope": "library-wide", "config": "rerank", "i": 3, "rank": 2, "ms": 10.0, "fb": 0}) + "\n\n", encoding="utf-8")
    assert qasper_run.load_progress(path)[("library-wide", "rerank", 3)]["rank"] == 2 and qasper_run.load_progress(tmp_path / "none") == {}


def test_an_unknown_config_or_scope_stops_the_run_before_any_work():
    for kwargs in ({"configs": ("hyb-rerank",)}, {"scopes": ("paper",)}):
        try:
            qasper_run.evaluate(1, **kwargs)
        except SystemExit as stop:
            assert "choose from" in str(stop)
        else:
            raise AssertionError(f"{kwargs} was accepted")


def test_a_blank_collection_prefix_falls_back_to_docs(monkeypatch):
    import importlib

    from app import settings

    monkeypatch.setenv("COLLECTION_PREFIX", "   ")
    try:
        assert importlib.reload(settings).COLLECTION == "docs"
    finally:
        monkeypatch.delenv("COLLECTION_PREFIX")
        importlib.reload(settings)
