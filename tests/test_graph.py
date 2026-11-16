import asyncio

from conftest import ScriptedModel
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import graph
from app import ingest


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{name}{len(args)}"}])


def add_doc(store):
    store.add_documents([Document(
        id="a:0", page_content="needle needle: TTFB 219ms",
        metadata={"doc_hash": "a", "source": "a.pdf", "headings": "4.4 TTS", "chunk_index": 0, "n_chunks": 1},
    )])
    path = ingest.markdown_path("a.pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Paper\n\n## 4.4 TTS\n\nTTFB 219ms\n", encoding="utf-8")


def run(model, question, thread="t1", path=None, owner=None):
    async def go():
        async with graph.open_checkpointer(str(path)) as saver:
            agent = graph.build_agent(saver, model=model)
            return await agent.ainvoke({"messages": [HumanMessage(question)]}, {"configurable": {"thread_id": thread, "user_id": owner}})
    return asyncio.run(go())


def system_text(messages):
    return messages[0].text


def test_prefetch_puts_passages_in_prompt_and_state(store, fake_rerank, tmp_path):
    add_doc(store)
    model = ScriptedModel(replies=[AIMessage(content="219ms (a.pdf, 4.4 TTS)")])
    out = run(model, "what is the TTFB?", path=tmp_path / "s.db")
    assert "a.pdf | 4.4 TTS | chunk 0" in system_text(model.seen[0])  # the model saw the hit without calling a tool
    assert out["cited_chunks"] == [{"source": "a.pdf", "chunk_index": 0, "headings": "4.4 TTS"}]
    assert out["messages"][-1].text.startswith("219ms")
    assert not any(isinstance(m, ToolMessage) for m in out["messages"])  # prefetch is not stored as a conversation message


def test_tool_loop_then_answer(store, fake_rerank, tmp_path):
    add_doc(store)
    model = ScriptedModel(replies=[call("grep_document", source="a.pdf", pattern="ttfb"), AIMessage(content="done")])
    out = run(model, "find ttfb", path=tmp_path / "s.db")
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].text == "line 5: TTFB 219ms" and out["messages"][-1].text == "done"


def test_tool_call_limit_stops_the_loop(store, fake_rerank, tmp_path, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_TOOL_CALLS", 2)
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", False)  # with sub-agents on, the lead's budget is AGENT_TOOL_CALLS plus AGENT_SUBAGENT_CALLS
    add_doc(store)
    calls = [call("grep_document", source="a.pdf", pattern=f"p{i}" + "x" * i) for i in range(4)]
    model = ScriptedModel(replies=[*calls, AIMessage(content="giving up")])
    out = run(model, "keep searching", path=tmp_path / "s.db")
    tools_run = [m for m in out["messages"] if isinstance(m, ToolMessage) and m.status != "error"]
    assert len(tools_run) == 2 and out["messages"][-1].text == "giving up"


def test_follow_up_turn_sees_earlier_turn(store, fake_rerank, tmp_path):
    add_doc(store)
    db = tmp_path / "s.db"  # the same file is reopened, like after an app restart
    run(ScriptedModel(replies=[AIMessage(content="first answer")]), "first question", path=db)
    second = ScriptedModel(replies=[AIMessage(content="second answer")])
    run(second, "and what about that?", path=db)
    texts = [m.text for m in second.seen[0][1:]]
    assert texts == ["first question", "first answer", "and what about that?"]
    other = ScriptedModel(replies=[AIMessage(content="x")])
    run(other, "new thread", thread="t2", path=db)
    assert [m.text for m in other.seen[0][1:]] == ["new thread"]  # threads do not leak into each other


def test_empty_store_prefetch_is_empty(store, tmp_path):
    model = ScriptedModel(replies=[AIMessage(content="no docs")])
    out = run(model, "anything", path=tmp_path / "s.db")
    assert out["cited_chunks"] == [] and "nothing relevant found yet" in system_text(model.seen[0])
