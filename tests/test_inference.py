from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek
from langchain_sarvam import ChatSarvam

from app import inference as a
from app import settings


def chunk(text, i):
    return Document(id=f"h:{i}", page_content=text, metadata={"source": "p.pdf", "headings": f"Sec {i}"})


def fake_llm(reply="It costs 2997 [1]."):
    return GenericFakeChatModel(messages=iter([AIMessage(reply)]))


def test_prompt_numbers_chunks_and_includes_question():
    _, (_, human) = a.build_prompt("How much?", [chunk("alpha", 1), chunk("beta", 2)])
    assert "[1] p.pdf | Sec 1\nalpha" in human and "[2] p.pdf | Sec 2\nbeta" in human
    assert human.endswith("Question: How much?")


def test_answer_returns_text_and_sources_in_citation_order(monkeypatch):
    chunks = [chunk("alpha", 1), chunk("beta", 2)]
    monkeypatch.setattr(a, "retrieve", lambda q, owner=None: chunks)
    monkeypatch.setattr(a, "get_llm", fake_llm)
    result = a.answer("How much?")
    assert result.text == "It costs 2997 [1]." and result.sources == chunks


def test_no_chunks_means_no_llm_call(monkeypatch):
    def boom():
        raise AssertionError("must not call the LLM")

    monkeypatch.setattr(a, "retrieve", lambda q, owner=None: [])
    monkeypatch.setattr(a, "get_llm", boom)
    assert a.answer("anything") == a.Answer(a.NOT_FOUND, [])


def test_get_llm_follows_the_provider(monkeypatch):
    # The chat models read their keys from the environment at construction, so both names are set here: CI has no .env.
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "sarvam")
    monkeypatch.setattr(settings, "LLM_MODEL", "sarvam-105b")
    a.get_llm.cache_clear()
    try:
        llm = a.get_llm()
        assert isinstance(llm, ChatSarvam) and llm.model_name == "sarvam-105b"
    finally:
        a.get_llm.cache_clear()
    monkeypatch.setattr(settings, "LLM_PROVIDER", "deepseek")
    monkeypatch.setattr(settings, "LLM_MODEL", "deepseek-v4-flash")
    a.get_llm.cache_clear()
    try:
        assert isinstance(a.get_llm(), ChatDeepSeek)
    finally:
        a.get_llm.cache_clear()


def test_a_sarvam_key_is_required_only_when_chosen(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "sarvam")
    a.get_llm.cache_clear()
    try:
        import pytest

        with pytest.raises(RuntimeError, match="SARVAM_API_KEY"):
            a.get_llm()
    finally:
        a.get_llm.cache_clear()
