import pytest
from ag_ui_langgraph import LangGraphAgent
from conftest import ScriptedModel
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import build_agent
from app import settings
from backend.main import app

client = TestClient(app)


def agent(reply: str):
    model = ScriptedModel(replies=[AIMessage(content=reply)])
    return LangGraphAgent(name="rag_agent", graph=build_agent(InMemorySaver(), model=model), emit_raw_events=False)


@pytest.fixture
def two_models(monkeypatch):
    monkeypatch.setattr(settings, "LLM_CHOICES", ("nvidia:a", "sarvam:b"))
    app.state.chat_agents = {"nvidia:a": agent("from a"), "sarvam:b": agent("from b")}
    app.state.chat_agent = app.state.chat_agents["nvidia:a"]
    yield
    del app.state.chat_agents, app.state.chat_agent


def ask(model, thread):
    props = {"model": model} if model else {}
    return client.post("/chat", json={"threadId": thread, "runId": thread, "state": {}, "tools": [], "context": [], "forwardedProps": props,
                                      "messages": [{"id": thread, "role": "user", "content": "q"}]})


def test_models_lists_the_configured_choices(two_models, user_store):
    assert client.get("/models").json() == {"models": ["nvidia:a", "sarvam:b"]}


def test_the_chosen_model_answers_and_the_first_is_the_default(two_models, user_store, fake_rerank):
    assert "from b" in ask("sarvam:b", "m1").text
    assert "from a" in ask(None, "m2").text


def test_a_model_that_is_not_listed_is_refused(two_models, user_store):
    assert ask("deepseek:expensive", "m3").status_code == 400


def test_static_files_are_revalidated_so_a_deploy_reaches_open_browsers():
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"
