# HITL spike: results

Date: 2026-11-19. Test file: `tests/test_hitl_spike.py`. All models are scripted. No DeepSeek calls.
No production code changed. The spike adds a throwaway `ask_user` tool and builds the AG-UI adapter with `emit_interrupt_outcome=True`.

## Verdict

**Go for H3 (`ask_user`).** The real agent (Prefetch, tool limit, summarization) pauses and resumes through `POST /chat`.
H3 must close five gaps (below). One check still needs the real model.

## What works (8 tests pass)

| Spike test | Result |
|---|---|
| 1. Pause, restart, resume | Works with `AsyncSqliteSaver` and a new connection. The model sees the answer as the tool result. |
| 2. Approve, edit, reject | Work as the docs say. Nothing runs before the person decides. |
| 3. Second resume of the same pause | Ignored without an error. The model is not called. The pause cannot be replayed. |
| 4. Other user resumes the thread | 404. |
| 5. Long thread, summary runs | The history stays valid (no orphan tool results). Structure only. |
| 6. Pause in the same turn as a summary | The pending tool call is kept. The answer reaches the tool. |

## Gaps for H3 (found by the spike)

Status in PR #36: gaps 1 to 4 are closed. Gap 5 (expiry) was dropped: the owner chose that a pause has no time limit (a person who comes back can always answer).

| # | Gap | Evidence |
|---|---|---|
| 1 | `backend/main.py` must build the adapter with `emit_interrupt_outcome=True`. | Without it there is no `outcome` on `RUN_FINISHED`. |
| 2 | A resume spends a second chat quota. | xfail test 8: 2 chats used, 1 planned. |
| 3 | A run that stops at a question is saved as `ok`. | xfail test 9: status is `ok`, plan says `paused`. |
| 4 | A second resume gives no message. | Test 3. H3 should answer with a clear error. |
| 5 | The pause expiry is not built. | Test 7 is skipped. A pause waits for ever today. |

Also: the `options` of an interrupt are only in `metadata.langgraph.raw`. The page must read them from there, or H3 must map them.

## Not verified

- Whether DeepSeek's summary keeps the person's answer (test 5 live). Needs the owner's approval to spend credits.
- The page: card, resume call, reload during a pause.
- The expiry (test 7).

## Test status

8 passed, 2 skipped (real-model summary, expiry), 2 xfailed strict (quota, run record).
The xfail marks come off when H3 fixes gaps 2 and 3.
