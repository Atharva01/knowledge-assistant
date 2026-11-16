# TODO: `read_paper` sub-agent

Source plan: [subagents-implementation-plan.md](subagents-implementation-plan.md) (task IDs T1 to T9 match it). Design: [subagents-read-paper.md](subagents-read-paper.md).
Work in order. Do not start a phase before the previous gate passes. One small commit per item, `Co-Authored-By` trailer on each, never merge without being asked.

## Branch tree (nothing but the integration branch reaches main)

```
main
 +-- integration/subagents                 the only branch that may PR into main (opened last)
      |-- feat/subagents-eval              T1, T2: cross-paper questions, harness flags, baseline numbers
      |-- feat/subagents-trace             T7: detail.subagent in the recorder (independent, small)
      |-- feat/subagents-core              T3, T4, T5 + their tests: settings, read_paper, wiring (starts after the Phase 1 gate)
      +-- feat/subagents-compare           T8: results write-up and README (last, needs core)
```

Rules (same as the hardening tree):
- Every feature PR targets `integration/subagents`, not `main`. Open them as drafts.
- Tests go in the same feature PR as the code they cover, not in a separate PR.
- Merge with merge commits (no squash, no rebase). Before merging a child, merge `integration/subagents` into it.
- Order: eval, then trace (any time), then core after the gate says go, then compare. If the gate says no-go, close core and compare; the integration PR then carries only eval and the write-up.
- Last: one PR `integration/subagents` into `main`, merged only when you say so.
- Commits: small, one per checklist item, with the `Co-Authored-By` trailer.
- Follow-ups in Phase 5 are separate: each gets its own branch from `main` and its own integration PR if it grows.

## Phase 0: Setup

- [ ] Answer the open decisions (defaults in brackets): D-a go/no-go thresholds [wrong on 2+ of 8, or 4-call cap hit on 3+ of 8], D-b inner model [same as lead], D-d who picks papers [the lead].
- [ ] Create `integration/subagents` from `origin/main` (PR #20 is merged; the branch guard only lets `integration/*` or `hotfix/*` target `main`). Push it, then cut `feat/subagents-eval` and `feat/subagents-trace` from it.
- [ ] Commit the design docs in `docs/designs/` (untracked on `spike/docling-rs`) to `integration/subagents` first, so every feature branch starts with them.
- [ ] Pick the user library for the eval (`docs/raw/u1` has 7 papers) and confirm the papers are ingested for that user.

## Phase 1: Measure first (gate) — branch `feat/subagents-eval`, and `feat/subagents-trace` for T7

- [ ] T1: write `eval/cross_paper.jsonl`, 8 questions you would really ask, each with `sources` and one `answer_contains` string per paper.
- [ ] T1: add `--qa FILE`, `--variant base|subagent` and `--skip-oneshot` to `eval/agent_run.py`.
- [ ] T2: run the baseline, save correct count, p50/p95, tool calls and tokens, and read the traces in `/runs`.
- [ ] GATE: apply D-a. No gap means stop and write up "single agent already fine" in `docs/designs/subagents-results.md`. A gap means continue.

## Phase 2: Build (only after the gate says go) — branch `feat/subagents-core` (T7 is on `feat/subagents-trace`)

- [ ] T3: settings in `app/settings.py`: `AGENT_SUBAGENTS` (false), `AGENT_SUBAGENT_CALLS` (6), `AGENT_SUBAGENT_TOOL_CALLS` (4), `SUBAGENT_MAX_CHARS` (2500).
- [ ] T4: `agent/subagent.py`: `paper_tools(source)` with the source fixed in a closure; async `read_paper` tool that validates the source, builds the inner config with the parent's `user_id`, callbacks and `metadata={"subagent": ...}`, caps the result, and returns `reader failed (<Class>)` on error.
- [ ] T5: wire it in `agent/graph.py` behind the setting: tool list, per-tool limit, lead limit raised, two prompt sentences only when on. Setting off must stay identical to today.
- [ ] T7: `backend/trace.py`: store `metadata["subagent"]` in `detail` of llm and tool steps (no migration).

## Phase 3: Tests (`tests/test_subagent.py`, committed on `feat/subagents-core`; the trace test on `feat/subagents-trace`)

- [ ] Only the fixed source is reachable from the inner tools.
- [ ] Owner isolation: user B cannot read user A's paper through `read_paper`. This guards the P1 data leak.
- [ ] Unknown source returns error text.
- [ ] Inner failure is caught and returns only the exception class.
- [ ] Result is cut to `SUBAGENT_MAX_CHARS`.
- [ ] Limits: over the per-tool limit returns an error text; lead can still use other tools afterwards.
- [ ] Setting off: tool list and system prompt unchanged (extend `tests/test_graph.py`).
- [ ] Trace: inner steps carry `detail.subagent`, tokens are summed, inner reads count as citation evidence.
- [ ] Two `read_paper` calls at once: unique `seq`, no lost steps.
- [ ] Full suite, ruff, pyright and `uv lock --check` pass.

## Phase 4: Compare and ship — branch `feat/subagents-compare`, then the final integration PR

- [ ] T8: rerun the same questions with `--variant subagent`; write `docs/designs/subagents-results.md` (correctness, latency, tokens, unsupported-citation runs, per-call compile cost).
- [ ] Document the setting and the trade-off in the README.
- [ ] Merge the feature PRs into `integration/subagents` bottom-up, then open the draft PR `integration/subagents` into `main`; list what is not verified; wait for your explicit go before merging.

## Phase 5: Follow-ups (separate PRs, not part of this one)

- [ ] T9: move the prefetch passages out of the system message so DeepSeek's prefix cache can hit; measure the hit rate first.
- [ ] Record cache hit and miss tokens per step and in `/metrics` (needs a migration).
- [ ] If Phase 4 shows the single-lead design falls short: revisit the planner and reducer graph (approach B).
- [ ] Optional: a cheaper model for the readers (D-b), caching reader results.
