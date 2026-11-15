import pytest

from eval import run


def test_dense_reads_the_owners_collection(monkeypatch):
    seen = []

    class Store:
        def similarity_search_with_score(self, q, k):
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
