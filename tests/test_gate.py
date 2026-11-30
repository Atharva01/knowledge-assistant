"""The query gate's decision (docs/designs/query-gate-design.md): no model, every dependency faked."""
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import gate
from app import ingest
from eval import gate_check

LIBRARY = {
    "Patch-CLIP.pdf": "Patch-CLIP - Contrastive Health Record-Image Joint Training",
    "CXR-CML.pdf": "CXR-CML: Improved zero-shot classification of chest X-rays",
    "2603.05413v1.pdf": "Building Enterprise Realtime Voice Agents from Scratch",
}
NAMES = sorted(LIBRARY)
ONE = {"CXR-CML.pdf": LIBRARY["CXR-CML.pdf"]}
TWO = {k: LIBRARY[k] for k in ("Patch-CLIP.pdf", "CXR-CML.pdf")}
DOC = Document(id="a:0", page_content="x", metadata={"source": "a.pdf", "headings": "S", "chunk_index": 0})


def decide(message, *before, label="specific", score=0.0, library=LIBRARY):
    calls = {"classify": 0, "search": 0}

    def classify(text, recent):
        calls["classify"] += 1
        calls["recent"] = recent
        if isinstance(label, Exception):
            raise label
        return label

    def search():
        calls["search"] += 1
        return [DOC], score

    out = gate.decide([*before, HumanMessage(message)], library=lambda: library, classify=classify, search=search)
    return out, calls


def gate_message(decision):
    return AIMessage(decision.reply, additional_kwargs=decision.extra)


@pytest.mark.parametrize("text", ["hi", "Hello!", "  what can you   do? ", "help"])
def test_greetings_and_help_get_a_fixed_reply_without_the_model(text):
    out, calls = decide(text, library={})
    assert (out.action, out.rule, calls["classify"]) == ("reply", 3, 0) and out.reply == gate.CAPABILITIES


def test_list_my_papers_names_every_file_without_the_model():
    out, calls = decide("List my papers.")
    assert (out.action, out.rule, calls["classify"]) == ("reply", 4, 0)
    assert all(name in out.reply for name in LIBRARY)


def test_a_phrase_inside_a_longer_message_is_not_a_fixed_reply():
    assert decide("help me understand the loss function")[0].action == "pass"


def test_a_link_skips_the_gate_even_with_no_documents():
    out, calls = decide("what is on https://example.org/x ?", library={})
    assert (out.action, out.rule, calls["classify"]) == ("pass", 2, 0)


def test_no_documents_asks_for_an_upload():
    out, calls = decide("what is the latency?", library={})
    assert (out.action, out.rule, calls["classify"]) == ("reply", 5, 0) and "Upload" in out.reply
    assert "no papers" in decide("list my papers", library={})[0].reply.lower()


def test_a_long_message_skips_the_model():
    out, calls = decide("a" * 601)
    assert (out.action, out.rule, calls["classify"]) == ("pass", 7, 0)


@pytest.mark.parametrize("error", [TimeoutError("slow"), ValueError("bad answer"), KeyError("answers")])
def test_a_failing_model_means_todays_flow(error):
    out, _ = decide("what is this?", label=error)
    assert (out.action, out.rule, out.error) == ("pass", 8, type(error).__name__)


def test_any_failure_inside_the_gate_means_todays_flow():
    def broken():
        raise RuntimeError("store down")

    out = gate.decide([HumanMessage("what is the latency?")], library=broken, classify=None, search=None)
    assert (out.action, out.rule, out.error) == ("pass", 0, "RuntimeError")


def test_specific_goes_through_without_a_second_search():
    out, calls = decide("what is the latency?", label="specific")
    assert (out.action, out.rule, out.docs, calls["search"]) == ("pass", 11, None, 0)


def test_unclear_with_a_weak_search_asks_for_context():
    out, _ = decide("hmm ok", label="unclear", score=-6.1)
    assert (out.action, out.rule, out.score) == ("reply", 10, -6.1) and out.extra == {"gate": "question"}


def test_unclear_with_a_strong_search_goes_through_and_keeps_the_passages():
    out, calls = decide("learning rate?", label="unclear", score=-5.9)
    assert (out.action, out.rule, out.docs, calls["search"]) == ("pass", 11, [DOC], 1)


def test_the_gate_never_blocks_twice_in_a_row():
    first, _ = decide("hmm ok", label="unclear", score=-10)
    again, _ = decide("asdf", HumanMessage("hmm ok"), gate_message(first), label="unclear", score=-10)
    assert again.action == "pass"


def test_a_short_reply_to_the_agents_own_question_is_not_blocked():
    asked = AIMessage("Do you mean the first or the second experiment?")
    assert decide("the second", HumanMessage("q"), asked, label="unclear", score=-10)[0].action == "pass"


def test_a_cancelled_ask_user_question_is_not_blocked():
    call = AIMessage("", tool_calls=[{"name": "ask_user", "args": {}, "id": "c1"}])
    cancelled = ToolMessage(gate.CANCELLED, tool_call_id="c1")
    assert decide("hmm", HumanMessage("q"), call, cancelled, label="unclear", score=-10)[0].action == "pass"


def test_only_the_latest_exchange_goes_to_the_model_cut_short():
    _, calls = decide("and it?", HumanMessage("old"), AIMessage("old answer"), HumanMessage("q" * 900), AIMessage("a" * 900))
    assert calls["recent"] == ["user: " + "q" * 300, "assistant: " + "a" * 300]


# ---- which paper ----

def task(message, *before, label="summarize", library=LIBRARY):
    return decide(message, *before, label=label, library=library)[0]


@pytest.mark.parametrize("text", ["summarize CXR-CML", "summarise cxr cml for me", "summarize the patch clip paper"])
def test_summarize_takes_the_named_paper_by_file_stem_or_short_title(text):
    out = task(text)
    assert out.action == "task" and out.task == "summarize" and len(out.sources) == 1


def test_summarize_this_uses_the_one_paper_the_last_answer_cited():
    cited = AIMessage("It is 219 ms (CXR-CML.pdf, Results).")
    assert task("summarize this paper", HumanMessage("q"), cited).sources == ["CXR-CML.pdf"]


def test_summarize_with_one_paper_in_the_library_uses_it():
    assert task("what is this?", library=ONE).sources == ["CXR-CML.pdf"]


def test_summarize_with_no_way_to_tell_asks_which():
    out = task("summarize this paper")
    assert (out.action, out.rule) == ("reply", 9) and out.extra["gate"] == "question"
    assert out.extra["pending"] == {"task": "summarize", "options": NAMES, "fixed": []}
    assert all(f"{i}. {name}" in out.reply for i, name in enumerate(NAMES, 1))


def test_summarize_naming_two_papers_asks_which_of_them():
    assert task("summarize CXR-CML and Patch-CLIP").extra["pending"]["options"] == ["CXR-CML.pdf", "Patch-CLIP.pdf"]


def test_a_gate_reply_never_counts_as_citing_papers():
    listed, _ = decide("list my papers", library=TWO | {"x.pdf": "X"})
    out = task("compare them", HumanMessage("list my papers"), gate_message(listed), label="compare", library=TWO | {"x.pdf": "X"})
    assert out.action == "reply"


def test_compare_takes_two_named_papers():
    out = task("compare CXR-CML with Patch-CLIP", label="compare")
    assert (out.action, out.task, out.sources) == ("task", "compare", ["CXR-CML.pdf", "Patch-CLIP.pdf"])


def test_compare_one_named_plus_the_one_other_cited_paper():
    cited = AIMessage("(Patch-CLIP.pdf, Method)")
    assert task("compare it with CXR-CML", HumanMessage("q"), cited, label="compare").sources == ["CXR-CML.pdf", "Patch-CLIP.pdf"]


def test_compare_them_uses_the_cited_papers():
    cited = AIMessage("(Patch-CLIP.pdf, Method) and (CXR-CML.pdf, Method)")
    assert task("compare them", HumanMessage("q"), cited, label="compare").sources == ["CXR-CML.pdf", "Patch-CLIP.pdf"]


def test_compare_with_exactly_two_papers_uses_both():
    assert task("compare my papers", label="compare", library=TWO).sources == ["CXR-CML.pdf", "Patch-CLIP.pdf"]


def test_compare_with_one_paper_says_it_needs_two():
    out = task("compare my papers", label="compare", library=ONE)
    assert out.action == "reply" and "two" in out.reply and "pending" not in out.extra


def test_compare_one_named_asks_for_the_other_and_remembers_it():
    out = task("compare CXR-CML", label="compare")
    assert out.extra["pending"] == {"task": "compare", "options": ["2603.05413v1.pdf", "Patch-CLIP.pdf"], "fixed": ["CXR-CML.pdf"]}


def test_compare_naming_four_papers_asks_for_at_most_three():
    library = {**LIBRARY, "MM-DETR.pdf": "MM-DETR: mammography"}
    out = task("compare CXR-CML, Patch-CLIP, MM-DETR and 2603.05413v1", label="compare", library=library)
    assert out.action == "reply" and "up to 3" in out.reply and len(out.extra["pending"]["options"]) == 4


def test_a_missing_file_is_reported():
    out = task("summarise attention.pdf for me", library=ONE)
    assert out.action == "reply" and "don't have attention.pdf" in out.reply and "CXR-CML.pdf" in out.reply


def test_a_file_name_with_spaces_is_found_not_reported_missing():
    library = {"Speech Enhancement - Module 6.pdf": "Speech Enhancement", **ONE}
    assert task("summarize Speech Enhancement - Module 6.pdf", library=library).sources == ["Speech Enhancement - Module 6.pdf"]


def test_a_file_called_paper_is_not_named_by_the_word_paper():
    library = {"paper.pdf": "A title", **ONE}
    assert task("summarize this paper", library=library).action == "reply"
    assert task("summarize paper.pdf", library=library).sources == ["paper.pdf"]


# ---- answering "which paper?" ----

def pending(message="summarize this paper", label="summarize"):
    return HumanMessage(message), gate_message(task(message, label=label))


@pytest.mark.parametrize("answer,chosen", [("2", NAMES[1]), ("#2", NAMES[1]), ("2.", NAMES[1]),
                                           ("CXR-CML.pdf", "CXR-CML.pdf"), ("the CXR-CML one please", "CXR-CML.pdf")])
def test_a_number_or_name_runs_the_waiting_task_without_the_model(answer, chosen):
    out, calls = decide(answer, *pending())
    assert (out.action, out.rule, out.task, out.sources, calls["classify"]) == ("task", 6, "summarize", [chosen], 0)


def test_two_numbers_answer_a_comparison():
    assert decide("1 and 3", *pending("compare", "compare"))[0].sources == [NAMES[0], NAMES[2]]


def test_the_already_named_paper_counts_toward_the_comparison():
    assert decide("2", *pending("compare CXR-CML", "compare"))[0].sources == ["CXR-CML.pdf", "Patch-CLIP.pdf"]


@pytest.mark.parametrize("answer", ["what dataset does Patch-CLIP use?", "summarize table 2", "9", "1 and 2"])
def test_anything_else_drops_the_waiting_task(answer):
    out, calls = decide(answer, *pending())
    assert out.rule != 6 and calls["classify"] == 1


# ---- reading for a task ----

PAPER = ("## My Title\n\nAuthors\n\nWe study X in this abstract.\n\n## 1 Introduction\n\nintro text\n\n## 2 Method\n\nmethod text\n\n"
         "## 5 Conclusion\n\nconcluding text\n\n## References\n\nrefs")


def read(md):
    return gate.task_context(["a.pdf"], lambda source: md)


def test_a_task_reads_the_opening_introduction_and_ending():
    text, seen = read(PAPER)
    assert all(s in text for s in ("We study X", "intro text", "concluding text", "a.pdf"))
    assert "method text" not in text and "refs" not in text
    assert {("a.pdf", "My Title"), ("a.pdf", "1 Introduction"), ("a.pdf", "5 Conclusion")} <= set(seen)


def test_discussion_stands_in_for_a_missing_conclusion():
    assert "talk" in read(PAPER.replace("5 Conclusion", "4 Discussion").replace("concluding text", "talk"))[0]


def test_a_document_without_those_sections_is_read_from_the_start_and_capped():
    text, _ = read("## Receipt\n\n" + "y" * 40_000)
    assert 11_000 < text.count("y") <= 12_000


def test_each_part_is_capped():
    text, _ = read(PAPER.replace("intro text", "Q" * 9_000).replace("We study X in this abstract.", "Z" * 9_000))
    assert 4_000 < text.count("Q") <= 5_000 and 3_000 < text.count("Z") <= 4_000


def test_missing_markdown_gives_nothing_to_read():
    assert gate.task_context(["a.pdf"], lambda source: None) is None


def test_titles_come_from_the_first_heading(user_store, tester):
    user_store.add([Document(id="a:0", page_content="x", metadata={
        "doc_hash": "a", "source": "a.pdf", "headings": "", "chunk_index": 0, "n_chunks": 1})])
    path = ingest.markdown_path("a.pdf", tester.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("## The Title\n", encoding="utf-8")
    assert gate.library_titles(tester.id) == {"a.pdf": "The Title"}


# ---- the Laya request ----

@pytest.mark.parametrize("host,url", [
    ("", "http://127.0.0.1:11434"), ("172.17.0.1:11434", "http://172.17.0.1:11434"),
    ("http://host.docker.internal:11434/", "http://host.docker.internal:11434"), ("myhost", "http://myhost:11434"),
])
def test_the_ollama_address_comes_from_ollama_host(monkeypatch, host, url):
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert gate._ollama_url() == url


def fake_post(monkeypatch, body):
    sent = {}

    def post(url, json=None, timeout=None):
        sent.update(url=url, json=json, timeout=timeout)
        return type("R", (), {"raise_for_status": lambda self: None, "json": lambda self: body})()

    monkeypatch.setattr(gate.httpx, "post", post)
    return sent


def test_laya_gets_one_choice_question_with_the_labels_in_a_fixed_order(monkeypatch):
    sent = fake_post(monkeypatch, {"answers": {"kind": {"choice": "compare"}}})
    assert gate.laya_label("compare them", ["user: q"]) == "compare"
    assert sent["url"].endswith("/v1/systemone") and sent["timeout"] == 10
    assert sent["json"]["state"] == {"recent_conversation": ["user: q"], "message": "compare them"}
    assert list(sent["json"]["questions"]["kind"]["criteria"]) == ["specific", "summarize", "compare", "unclear"]


def test_the_warm_up_waits_for_the_model_to_load_and_keeps_it_loaded(monkeypatch):
    # seen with Ollama 0.40.17: a request that times out during the load cancels the load
    sent = fake_post(monkeypatch, {"answers": {"kind": {"choice": "unclear"}}})
    gate.warm_up()
    assert sent["timeout"] >= 60 and sent["json"]["keep_alive"] == -1


@pytest.mark.parametrize("body", [{"answers": {"kind": {"choice": "banana"}}}, {"error": "no"}])
def test_an_unexpected_laya_answer_raises(monkeypatch, body):
    fake_post(monkeypatch, body)
    with pytest.raises((ValueError, KeyError)):
        gate.laya_label("x", [])


# ---- the accuracy check (eval/gate_check.py) ----

def test_the_accuracy_check_counts_blocked_misrouted_and_correct():
    def row(expect, action="pass", rule=11, label=None, task=""):
        return expect, gate.Decision(action, rule, label=label, task=task)

    out = gate_check.measures([
        row("specific"), row("specific", "reply", 10, "unclear"), row("specific", "reply", 9, "summarize"),
        row("summarize", "task", 9, "summarize", "summarize"), row("compare", "reply", 9, "compare"),
        row("compare", "pass", 11, "specific"), row("unclear", "reply", 10, "unclear"),
    ], [0.2, 0.4, 0.3])
    assert out["real questions blocked"] == (1, 3) and out["real questions turned into a task"] == (1, 3)
    assert out["summarize and compare routed correctly"] == (2, 3) and out["unclear messages asked for context"] == (1, 1)
    assert out["median label seconds"] == 0.3
