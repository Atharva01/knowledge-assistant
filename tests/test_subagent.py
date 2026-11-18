"""The read_paper sub-agent: one reader per paper, working for the same user as the lead, and nothing different when it is off."""
import asyncio

from conftest import ScriptedModel
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent import graph, subagent
from app import ingest, vectorstore
from backend import trace
from backend.models import RunStep


def call(name, id="c1", **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


def add_paper(owner, source="a.pdf", text="TTFB 219ms"):
    vectorstore.get_vector_store(owner).add_documents([Document(
        id=f"{source}:0", page_content=f"needle {text}",
        metadata={"doc_hash": source, "source": source, "headings": "4.4 TTS", "chunk_index": 0, "n_chunks": 1})])
    path = ingest.markdown_path(source, owner)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# Paper\n\n## 4.4 TTS\n\n{text}\n", encoding="utf-8")


def run_lead(lead, reader, owner, question="compare the papers", callbacks=None):
    async def go():
        agent = graph.build_agent(InMemorySaver(), model=lead, subagent_model=reader)
        config = {"configurable": {"thread_id": "t", "user_id": owner}, "callbacks": callbacks or []}
        return await agent.ainvoke({"messages": [HumanMessage(question)]}, config)
    return asyncio.run(go())


def tool_texts(out):
    return [m.text for m in out["messages"] if isinstance(m, ToolMessage)]


def test_the_reader_answers_from_its_paper_for_the_same_user(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    add_paper(tester.id)
    lead = ScriptedModel(replies=[call("read_paper", source="a.pdf", question="what is the TTFB?"), AIMessage(content="final")])
    reader = ScriptedModel(replies=[call("paper_grep", pattern="ttfb"), AIMessage(content="219ms (a.pdf, 4.4 TTS)")])
    out = run_lead(lead, reader, tester.id)
    assert tool_texts(out) == ["219ms (a.pdf, 4.4 TTS)"]
    assert "a.pdf" in reader.seen[0][0].text and reader.seen[0][1].text == "what is the TTFB?"  # its own prompt, and only the question
    assert reader.seen[1][-1].text == "line 5: TTFB 219ms"  # the grep ran on the user's own copy: the owner id reached the reader


def test_another_users_paper_is_out_of_reach(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    add_paper(tester.id + 1)  # someone else's library
    lead = ScriptedModel(replies=[call("read_paper", source="a.pdf", question="q"), AIMessage(content="final")])
    reader = ScriptedModel(replies=[])  # must never be called
    out = run_lead(lead, reader, tester.id)
    assert tool_texts(out) == ["No documents have been ingested yet."] and reader.seen == []


def test_an_unknown_file_name_comes_back_as_text(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    add_paper(tester.id)
    lead = ScriptedModel(replies=[call("read_paper", source="nope.pdf", question="q"), AIMessage(content="final")])
    out = run_lead(lead, ScriptedModel(replies=[]), tester.id)
    assert "Unknown source 'nope.pdf'" in tool_texts(out)[0] and "a.pdf" in tool_texts(out)[0]


def test_a_reader_that_fails_returns_only_the_class_name(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    add_paper(tester.id)
    lead = ScriptedModel(replies=[call("read_paper", source="a.pdf", question="q"), AIMessage(content="final")])
    out = run_lead(lead, ScriptedModel(replies=[]), tester.id)  # no reply prepared: the reader's model raises IndexError
    assert tool_texts(out) == ["reader failed (IndexError)"] and out["messages"][-1].text == "final"


def test_a_long_reader_answer_is_cut(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    monkeypatch.setattr(graph.settings, "SUBAGENT_MAX_CHARS", 10)
    add_paper(tester.id)
    lead = ScriptedModel(replies=[call("read_paper", source="a.pdf", question="q"), AIMessage(content="final")])
    out = run_lead(lead, ScriptedModel(replies=[AIMessage(content="x" * 500)]), tester.id)
    assert tool_texts(out) == ["x" * 10]


def test_a_reader_stops_at_its_tool_limit(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENT_TOOL_CALLS", 1)
    add_paper(tester.id)
    lead = ScriptedModel(replies=[call("read_paper", source="a.pdf", question="q"), AIMessage(content="final")])
    reader = ScriptedModel(replies=[call("paper_grep", "g1", pattern="a"), call("paper_grep", "g2", pattern="b"), AIMessage(content="stopped")])
    out = run_lead(lead, reader, tester.id)
    inner_tools = [m for m in reader.seen[-1] if isinstance(m, ToolMessage)]
    assert [m.status for m in inner_tools] == ["success", "error"] and tool_texts(out) == ["stopped"]


def test_the_lead_keeps_its_own_tools_after_the_readers(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    monkeypatch.setattr(graph.settings, "AGENT_TOOL_CALLS", 1)
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENT_CALLS", 2)
    add_paper(tester.id)
    reads = [call("read_paper", f"r{i}", source="a.pdf", question="q") for i in range(2)]
    lead = ScriptedModel(replies=[*reads, call("list_documents", "l1"), call("list_documents", "l2"), AIMessage(content="final")])
    reader = ScriptedModel(replies=[AIMessage(content="notes")] * 2)
    out = run_lead(lead, reader, tester.id)
    statuses = [m.status for m in out["messages"] if isinstance(m, ToolMessage)]
    assert statuses == ["success", "success", "success", "error"]  # two readers used the extra budget; list_documents still ran once (1 + 2 in all)


def test_two_readers_at_once_are_both_recorded(user_store, fake_rerank, tester, _tmp_db, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    add_paper(tester.id, "a.pdf", "TTFB 219ms")
    add_paper(tester.id, "b.pdf", "TTFB 300ms")
    both = AIMessage(content="", tool_calls=[
        {"name": "read_paper", "args": {"source": s, "question": "q"}, "id": f"r{s[0]}"} for s in ("a.pdf", "b.pdf")])
    lead = ScriptedModel(replies=[both, AIMessage(content="final")])
    reader = ScriptedModel(replies=[AIMessage(content="notes"), AIMessage(content="notes")])
    recorder = trace.start(_tmp_db, tester.id, "t", None)
    out = run_lead(lead, reader, tester.id, callbacks=[recorder])
    recorder.finish("ok", out["messages"][-1].text)
    with _tmp_db() as db:
        steps = list(db.query(RunStep).filter(RunStep.run_id == recorder.run_id))
    seqs = [s.seq for s in steps]
    assert len(seqs) == len(set(seqs)) and [s.kind for s in steps].count("llm") == 4  # lead twice, each reader once
    assert tool_texts(out) == ["notes", "notes"]


def test_the_tool_is_off_by_default_and_the_prompt_says_when_to_use_it_when_on(user_store, fake_rerank, tester, monkeypatch):
    assert graph.settings.AGENT_SUBAGENTS is False
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", True)
    add_paper(tester.id)
    lead = ScriptedModel(replies=[AIMessage(content="final")])
    run_lead(lead, ScriptedModel(replies=[]), tester.id)
    prompt = lead.seen[0][0].text
    assert "If the user asks for sub-agents" in prompt and "MUST use it" in prompt


def test_with_the_setting_off_nothing_changes(user_store, fake_rerank, tester, monkeypatch):
    monkeypatch.setattr(graph.settings, "AGENT_SUBAGENTS", False)
    add_paper(tester.id)
    lead = ScriptedModel(replies=[call("read_paper", source="a.pdf", question="q"), AIMessage(content="final")])
    out = run_lead(lead, ScriptedModel(replies=[]), tester.id)
    assert "read_paper" not in lead.seen[0][0].text  # not in the prompt ...
    assert "not a valid tool" in tool_texts(out)[0]  # ... and not a tool
    assert subagent.paper_tools("a.pdf")
