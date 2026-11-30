# Query gate implementation plan

> **For agentic workers:** use superpowers:executing-plans. Steps use checkboxes.

**Goal:** route vague and general `/chat` messages before any LLM call.

**Architecture:** `agent/gate.py` holds the whole decision as one function that takes the label, search and library functions as arguments. `Prefetch.before_agent` calls it and either ends the run with a reply, prepares a tool-less task turn, or continues as today. What the next turn needs (was it a question, which task waits) is stored on the gate's reply message, so there is no new conversation state to keep in step.

**Spec:** `docs/designs/query-gate-design.md`

## Global constraints

- `QUERY_GATE` off by default; off means today's behavior.
- No database migration, no page change, no new dependency (`httpx` is installed).
- Labels in this order: `specific`, `summarize`, `compare`, `unclear`.
- `GATE_MIN_RERANK` -6.0; Laya timeout 10 s; messages over 600 characters skip the gate.
- Reading limits per paper: opening 4,000, introduction 5,000, ending 3,000, fallback 12,000. At most 3 papers.
- Record no message text in the trace or logs.
- Deployment files are not changed here (separate pull request after the accuracy checks).

## Review focus

1. A file named `paper.pdf`: "summarize this paper" must not count as naming it.
2. A file name with spaces ("Speech Enhancement - Module 6.pdf") named in a message: found, not reported as missing.
3. After "which paper?", a real question that mentions a paper must be answered, not turned into the waiting task.
4. The agent asks for clarification in plain text and the person replies briefly: not blocked.
5. Anything inside the gate raises: the question goes through today's flow.

## Tasks

### 1. Search score
**Files:** `app/retrieve.py`, `tests/test_retrieve.py`
**Produces:** `retrieve_scored(query, k, n, source, owner) -> tuple[list[Document], float]`; the float is the best reranker score, `-inf` with no passages, `inf` if the reranker gave no score (so the gate lets the message through). `retrieve()` keeps its signature.
- [ ] Failing test, implement, pass, commit.

### 2. The decision
**Files:** `agent/gate.py` (new), `app/settings.py`, `tests/test_gate.py` (new)
**Produces:**
- `decide(messages, *, library, classify, search) -> Decision` where `library() -> dict[str, str]` (file name to title), `classify(message, recent) -> str`, `search() -> tuple[list[Document], float]`.
- `Decision(action: "pass"|"reply"|"task", rule: int, reply="", extra={}, task="", sources=[], label=None, score=None, docs=None, error=None)`; `extra` goes into the reply message's `additional_kwargs`: `{"gate": "reply"}` or `{"gate": "question", "pending": {...}}`.
- `task_context(sources, read) -> tuple[str, list[tuple[str, str]]]`: the text for the model and the (file, heading) pairs shown.
- `laya_label(message, recent) -> str`; `library_titles(owner) -> dict[str, str]`; `CANCELLED` (moved from `backend/routes/chat.py`).
- [ ] Failing tests for every rule row, both paper-selection lists, the pending answer, the double-block guard, fail-open, section reading and review focus 1 to 5.
- [ ] Implement, pass, commit.

### 3. Wire into the agent, chat and trace
**Files:** `agent/graph.py`, `backend/trace.py`, `backend/routes/chat.py`, `backend/main.py`, `backend/schemas.py`, `backend/models.py` (comments), `tests/test_gate_chat.py` (new)
**Consumes:** task 1 and 2.
- [ ] First test (the unproven part): a gate reply through `/chat` makes no model call, is streamed once, saved once, and the next turn works.
- [ ] Then: task turn offers no tools and gets the sections; "which paper?" answered by number; gate step recorded without text; resume of `ask_user` unaffected; a cancelled pause is not blocked; gate off unchanged.
- [ ] Implement, full suite, commit.

### 4. Docs and the accuracy check
**Files:** `README.md`, `eval/gate_check.py` (new), `docs/designs/query-gate-design.md`
- [ ] README: the three settings, what the gate does, Ollama version and model.
- [ ] `eval/gate_check.py <cases.jsonl>`: runs real Laya and search on labelled messages and prints the spec's pass measures.
- [ ] Smoke run with real Laya and reranker on a copy of the local database (no LLM calls). Commit.

### 5. Pull request
- [ ] `uv run pytest`, `uv run ruff check .`, `uv run pyright`; review the whole diff; push `integration/query-gate`; open the PR into `main` with design decisions; watch CI. Do not merge.
