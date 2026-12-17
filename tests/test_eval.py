import pytest

from eval import run


def test_dense_reads_the_owners_collection(monkeypatch):
    seen = []

    class Store:
        def search(self, q, k):
            return []

    monkeypatch.setattr(run, "get_vector_store", lambda owner=None: seen.append(owner) or Store())
    run.dense("q", 7)
    assert seen == [7]


def test_owner_id_resolves_a_username_and_rejects_unknown_ones(_tmp_db, tester, monkeypatch):
    monkeypatch.setattr(run, "SessionLocal", _tmp_db)
    assert run.owner_id("Tester") == tester.id  # case-insensitive, like logins
    assert run.owner_id("  TESTER ") == tester.id  # padded, like normalize_username
    with pytest.raises(SystemExit):
        run.owner_id("nobody")


def test_agent_run_can_read_another_question_file_and_skip_the_one_shot(tmp_path, monkeypatch):
    import asyncio
    import json

    from eval import agent_run

    qa = tmp_path / "cross.jsonl"
    qa.write_text(json.dumps({"q": "compare a and b", "answer_contains": ["alpha", "beta"]}) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval").mkdir()
    monkeypatch.setattr(agent_run, "retrieve", lambda *a, **k: [])
    monkeypatch.setattr(agent_run, "build_agent", lambda saver: object())
    monkeypatch.setattr(agent_run, "run_oneshot", lambda *a: pytest.fail("one-shot must be skipped"))

    async def fake_agent(agent, row, i, owner):
        return {"text": "alpha and beta", "s": 0.1, "tools": ["list_documents"], "tin": 10, "tout": 5}

    monkeypatch.setattr(agent_run, "run_agent", fake_agent)
    asyncio.run(agent_run.main(None, 1, qa, skip_oneshot=True))
    saved = json.loads((tmp_path / "eval" / "agent_run_answers.cross.json").read_text(encoding="utf-8"))
    assert saved[0]["oneshot"] is None and saved[0]["agent"] == "alpha and beta"


def test_a_failed_rerank_call_is_counted(monkeypatch):
    import logging

    from ragrefine import Candidate

    from app.rerank import VoyageReranker

    reranker = VoyageReranker("m", "k")
    monkeypatch.setattr(reranker, "_order", lambda *a: (_ for _ in ()).throw(TimeoutError()))
    failures = run.RerankFailures(logging.WARNING)
    logger = logging.getLogger("app.rerank")
    logger.addHandler(failures)
    try:
        reranker.rank("q", [Candidate(id="a", text="a", retrieval_rank=1, retrieval_score=0.0)])
    finally:
        logger.removeHandler(failures)
    assert failures.count == 1
