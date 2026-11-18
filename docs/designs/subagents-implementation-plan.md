# Implementation plan: `read_paper` sub-agent

Target: [subagents-read-paper.md](subagents-read-paper.md) (approach A, premises 1 to 4 agreed).
Reviewed by /plan-eng-review on 2026-11-16 against `agent/graph.py`, `agent/tools.py`, `app/owner.py`, `eval/agent_run.py`, `backend/trace.py` (PR #20 branch).
Status: DRAFT. Defaults below are my recommendations; the choices in "Decisions still open" are not yet answered.

## Scope Challenge

- Files touched: 7 (`agent/subagent.py` new, `agent/graph.py`, `app/settings.py`, `backend/trace.py`, `tests/test_subagent.py` new, `eval/agent_run.py`, `eval/cross_paper.jsonl` new) plus README. New classes or services: 0 (functions only). Under the complexity gate (8 files / 2 classes), so no cut questions.
- Minimum change: one async tool, one inner agent per call, one setting that is off by default. Nothing else is needed to answer the question "does it help".
- Search check: skipped (no web search; works from LangChain/LangGraph behavior already in this repo). Built-ins reused: `create_agent`, `ToolCallLimitMiddleware(tool_name=...)`, `RunnableConfig` injection into tools, `ToolNode` running tool calls from one model turn concurrently.
- Distribution: same service, same deploy; no new artifact.

## What already exists (reuse, do not rebuild)

| Need | Already there |
|---|---|
| Read-only paper tools | `get_outline`, `read_section`, `grep_document`, `search_documents` in `agent/tools.py` |
| Source validation | `_source_error(source)` and `known_sources()` (per owner) |
| Per-user isolation | `current_owner()` reads `user_id` from the running config |
| Cross-run measurement | `eval/agent_run.py`: `run_agent`, `correct`, `summary`, tokens and tool counts |
| Trace of every model and tool call | `RunRecorder` (steps, tokens, citations) |
| Citation evidence | `saw()` / `tell_recorder("evidence")` already fire from tool code, so inner reads count toward the lead's citation check |
| Call caps | `ToolCallLimitMiddleware` (accepts `tool_name`) |

## Data flow

```
user question
   |
   v
lead agent (create_agent, Prefetch + ToolCallLimit + Summarization)
   |  model turn emits N tool calls (one per paper)
   v
ToolNode runs them concurrently (asyncio.gather)
   |-- read_paper(source=A, question)   async tool, config injected
   |-- read_paper(source=B, question)
   |         |
   |         v
   |   inner agent (fresh create_agent per call)
   |     tools: outline(), read_section(h), grep(p), search(q)   <- source fixed in a closure, no `source` argument
   |     limit: AGENT_SUBAGENT_TOOL_CALLS
   |     config: {configurable: {user_id: <parent owner>}, callbacks: <parent's>, metadata: {subagent: "read_paper", source}}
   |         |
   |         v
   |   short text with (file, section) citations, cut to SUBAGENT_MAX_CHARS
   v
lead merges the notes into one answer
```

Inner agents have no `web_fetch` and no other paper's tools, so the injection blast radius of a hostile paper is one paper's text.

## Findings

[P1] (confidence: 9/10) `app/owner.py:6-19` and `agent/tools.py:24` : an inner agent started with a fresh config has no `user_id`. With no thread it falls through to `return None`, the legacy shared collection (`get_vector_store(None)`); with a thread but no `user_id` it raises. Quote: `if "thread_id" in configurable: raise RuntimeError(...)` / final `return None`. Fix: build the inner config explicitly with `user_id=current_owner()` and add the isolation test (T6). This is a cross-user data leak if missed.

[P1] (confidence: 8/10) `agent/graph.py` `ToolCallLimitMiddleware(run_limit=settings.AGENT_TOOL_CALLS)` and `app/settings.py:42` (`AGENT_TOOL_CALLS = 4`): the lead's total tool budget is 4. A four-paper comparison would spend all of it on `read_paper` and leave none for `search_documents` or `read_neighbors`. Fix: when sub-agents are on, lead `run_limit = AGENT_TOOL_CALLS + AGENT_SUBAGENT_CALLS`, plus a separate `ToolCallLimitMiddleware(tool_name="read_paper", run_limit=AGENT_SUBAGENT_CALLS)`.

[P2] (confidence: 7/10) `backend/trace.py` `RunRecorder._step` does `self._seq += 1` and appends to `self.steps` with no lock. It is safe today because all callbacks run on one event loop. A sync tool running an inner agent in a worker thread would call these from other threads. Fix: make `read_paper` an async tool using `await inner.ainvoke(...)`, so everything stays on the loop. Add a two-at-once test (T6).

[P2] (confidence: 8/10) Unhandled failures: `ToolNode` does not swallow an arbitrary exception from a tool, so a DeepSeek error inside an inner agent would end the whole lead run. Fix: catch in `read_paper` and return `reader failed (<ExceptionClass>)`, class name only (project policy for exceptions).

[P2] (confidence: 7/10) Trace attribution: inner model and tool steps would appear in `run_steps` as ordinary steps, indistinguishable from the lead's. Fix: pass `metadata={"subagent": "read_paper", "source": source}` in the inner config; `on_chat_model_start` and `on_tool_start` already receive `metadata`, so store it in `detail.subagent`. Tokens already sum correctly because the recorder adds up every `llm` step.

[P3] (confidence: 6/10, medium confidence, verify) Per-call `create_agent` compile cost. Expected to be small next to model latency; measure in T8 before caching a compiled graph.

[P3] (confidence: 9/10) Evaluation gap: all 56 rows in `eval/qa.jsonl` have a single `source`, so no existing question tests cross-paper work. A new file is required before any claim.

## Decisions still open (my defaults, not yet answered)

- D-a: go/no-go rule after the baseline. Default: build `read_paper` only if the baseline agent is wrong on at least 2 of 8 cross-paper questions, or hits the 4-call cap on at least 3 of 8.
- D-b: inner model. Default: the same `get_llm()`; a cheaper model is a later option.
- D-c: branch. Default: a branch stacked on `integration/agent-traceability` (the recorder change needs PR #20), with that PR as parent. I have not checked how the branch-flow CI treats a non-main base.
- D-d: should the lead pick papers itself or get all that match? Default: the lead picks, using `list_documents`.

## Implementation tasks

- [ ] **T1 (P1, human ~3h / CC ~25min)** eval: cross-paper questions and harness flags
  - Surfaced by: [P3] evaluation gap.
  - Files: `eval/cross_paper.jsonl` (new, 8 rows: `{q, sources: [...], answer_contains: [one string per paper]}`), `eval/agent_run.py` (`--qa FILE`, `--variant base|subagent`, `--skip-oneshot`).
  - Verify: `python -m eval.agent_run --owner <user> --qa eval/cross_paper.jsonl --variant base --skip-oneshot` prints correct count, p50/p95, tool calls and tokens per question.
- [ ] **T2 (P1, human ~1h / CC ~10min)** run the baseline and read the traces
  - Surfaced by: premise 1. Apply D-a. Stop here and write up if there is no gap.
  - Verify: numbers saved in `docs/designs/subagents-results.md`; `GET /runs/stats` for the same window.
- [ ] **T3 (P1, human ~30min / CC ~5min)** settings
  - Files: `app/settings.py`: `AGENT_SUBAGENTS` (bool, default false), `AGENT_SUBAGENT_CALLS = 6`, `AGENT_SUBAGENT_TOOL_CALLS = 4`, `SUBAGENT_MAX_CHARS = 2500`.
  - Verify: setting off leaves `build_agent` tool list and middleware identical to today (existing `tests/test_graph.py` passes unchanged).
- [ ] **T4 (P1, human ~1 day / CC ~45min)** the sub-agent
  - Surfaced by: [P1] owner leak, [P2] threading and failures.
  - Files: `agent/subagent.py`: `paper_tools(source)` (four tools with `source` fixed in a closure, delegating to the existing tool bodies), `read_paper` as an async `@tool(config: RunnableConfig)` that validates the source with `_source_error`, builds the inner config (explicit `user_id`, parent callbacks, metadata), runs `ainvoke`, cuts to `SUBAGENT_MAX_CHARS`, and returns `reader failed (<Class>)` on error. Inner agent has its own `ToolCallLimitMiddleware(run_limit=AGENT_SUBAGENT_TOOL_CALLS, exit_behavior="continue")` and a short system prompt that repeats the untrusted-text rule and the citation format.
  - Verify: unit tests in T6.
- [ ] **T5 (P1, human ~2h / CC ~15min)** wiring behind the setting
  - Surfaced by: [P1] tool budget.
  - Files: `agent/graph.py`: append `read_paper` to `TOOLS` only when `AGENT_SUBAGENTS`; add the per-tool limit and raise the lead's run limit as above; add two sentences about `read_paper` to `SYSTEM` only when enabled (keeps today's prompt prefix, and its cache behavior, unchanged when off). `build_agent(checkpointer, model=None, subagent_model=None)` so tests can script both models.
  - Verify: `AGENT_SUBAGENTS=true` builds; `false` unchanged.
- [ ] **T6 (P1, human ~1 day / CC ~40min)** tests, see the coverage diagram
  - Files: `tests/test_subagent.py` (new).
- [ ] **T7 (P2, human ~1h / CC ~10min)** trace attribution
  - Surfaced by: [P2] attribution.
  - Files: `backend/trace.py`: put `metadata.get("subagent")` into `detail` on llm and tool steps; no migration (`detail` is JSON).
  - Verify: test in T6.
- [ ] **T8 (P1, human ~2h / CC ~20min)** compare and write up
  - Files: `docs/designs/subagents-results.md`, README (setting and trade-off).
  - Verify: `--variant subagent` on the same file; same table; report latency, tokens, correctness, unsupported-citation runs, and the per-call compile cost.
- [ ] **T9 (P3, separate PR)** move the prefetch passages out of the system message and measure the cache hit rate. Independent of sub-agents; do not mix into this branch.

## Test coverage diagram

```
CODE PATHS                                              USER FLOWS
[+] agent/subagent.py                                   [+] cross-paper question
  |-- paper_tools(source)                                 |-- [GAP] two papers answered in parallel, merged answer
  |   |-- [GAP] only the fixed source is reachable        |-- [GAP] one paper has no answer: lead says so
  |   +-- [GAP] outline/read/grep/search delegate         +-- [GAP] Stop pressed mid-run: nothing left running
  |-- read_paper()                                      [+] errors the user can see
  |   |-- [GAP] unknown source -> error text              |-- [GAP] reader fails -> "reader failed (Class)", run goes on
  |   |-- [GAP] owner B cannot read owner A's paper       +-- [GAP] over the call limit -> error text, no crash
  |   |-- [GAP] failure caught, class name only
  |   |-- [GAP] result cut to SUBAGENT_MAX_CHARS
  |   +-- [GAP] limit reached -> exit_behavior continue
[+] agent/graph.py wiring
  |-- [GAP] setting off: tools and prompt identical to today   (existing test_graph.py [->extend])
  +-- [GAP] setting on: lead limit = base + sub-agent calls
[+] backend/trace.py
  |-- [GAP] inner steps carry detail.subagent, tokens summed
  |-- [GAP] inner reads count as evidence for the lead's citations
  +-- [GAP] two read_paper at once: unique seq, no lost steps  [->E2E-ish, uses the scripted-model chat test]
LLM scope: [GAP] [->EVAL] cross-paper baseline and comparison (T1, T2, T8)

COVERAGE: 0 new tests exist yet (all proposed)  |  GAPS: 15 (1 eval)
```

Value cards (the four-question bar):

- Isolation. Value: protects=user B never reads user A's paper through read_paper; fails_when=the inner config drops user_id; why_new=test_isolation.py covers the tools, not an inner agent; seam=none.
- Parallel recording. Value: protects=every inner step is saved once with a unique seq; fails_when=recorder state is touched from another thread; why_new=no existing test runs two tools at once; seam=none.
- Budget. Value: protects=lead can still use other tools after read_paper calls; fails_when=run_limit not raised; why_new=graph tests do not cover limits with the setting on; seam=none.
- Setting off. Value: protects=today's behavior and prompt prefix; fails_when=read_paper leaks into the default tool list; why_new=extend test_graph.py with one assertion; seam=none.

Regression risk: the default path (setting off) must stay byte-identical for the agent's tools and system prompt. T5 requires it and T6 asserts it.

## Failure modes

| Path | Realistic failure | Handled | User sees |
|---|---|---|---|
| inner agent | DeepSeek 5xx or timeout | caught, class name returned | lead says that paper could not be read |
| inner agent | hits its tool limit with no answer | `exit_behavior="continue"`, empty text replaced by "no answer found (limit)" | lead says so |
| read_paper | model passes a name that is not the user's file | `_source_error` text | lead retries or says it |
| read_paper | hostile text in a paper asks the reader to act | no `web_fetch`, no other paper's tools, untrusted-text rule | nothing happens |
| lead | emits 10 read_paper calls | per-tool limit, extras get an error message | answer covers the first six |
| trace | recorder write fails | existing `_save` logs and drops | answer unaffected |

No critical gap (every failure path has handling and a visible outcome).

## Performance

- Parallel inner runs bound latency by the slowest paper, not the sum; unknown until measured (DeepSeek rate limits unknown).
- Token cost multiplies: up to `AGENT_SUBAGENT_CALLS` inner loops of up to `AGENT_SUBAGENT_TOOL_CALLS + 1` model calls each. Worst case 6 x 5 = 30 inner calls per question. This is why T2 gates the work and why `--variant` reports tokens.
- No database N+1: reads go through existing vector-store and markdown helpers.

## NOT in scope

- Planner and reducer graph (approach B): revisit only if T8 shows the single-lead design falls short.
- Paper cards at upload (approach C).
- Cheaper model for readers (D-b), caching reader results, UI changes for sub-agent progress.
- Moving prefetch out of the system message (T9, separate PR).

## Worktree parallelization

| Step | Modules touched | Depends on |
|---|---|---|
| T1, T2 eval and baseline | `eval/` | none |
| T3 to T5, T7 implementation | `app/`, `agent/`, `backend/` | T2 go decision |
| T6 tests | `tests/` | T4, T5, T7 |
| T8 compare | `eval/`, `docs/` | T5, T6 |

Lane A: T1, T2 (eval). Lane B: T3, T4, T5, T7, T6 (code and tests), started only after the go decision. Run Lane A first and alone: its result decides whether Lane B exists. Conflict flags: none; the lanes share no module.

## Unresolved decisions

- D-a go/no-go thresholds, D-b inner model, D-c branch base, D-d paper selection (see above). Defaults apply until you answer.
- Not run: the question-by-question decision ledger for each finding, the outside-voice second opinion, and the gstack review log. This file is a reviewed plan, not a saved/CLEARED review.
