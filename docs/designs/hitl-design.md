# Human in the loop (HITL): design

Status: plan. Written 2026-11-19 for the owner of the project. Updated 2026-11-19: the spike gave a go (see `hitl-spike-results.md`), and the owner chose that **a pause has no time limit**. `ask_user` is built in PR #36.
Scope: the research paper synthesizer (PDF research papers only, answers that combine several papers). arXiv import is parked and not part of this plan.

## Scope

In scope:
- A way for the person to correct the agent after an answer (feedback).
- A way for the agent to stop and ask the person before it guesses (`ask_user`).
- An approval step before the agent starts many `read_paper` sub-agents (only after sub-agents are measured).

Out of scope: approval of web fetches or imports, review of comparison tables (that feature does not exist), CSV or other file types.

## Why

- The agent answers confidently even when the evidence is weak. The only guard today is a citation check that runs after the answer is sent and is stored, not used (`backend/trace.py`, `check_citations`).
- A question that fits several papers gets a guess, or a plain-text question that the page does not treat specially.
- The local `runs` table has zero rows. There is no record of when the agent was wrong. Feedback from the person creates that record.
- The self-correction plan has an open problem: the answer streams before it can be checked, so a rewrite shows the person two answers. A question to the person avoids a rewrite.

## What exists (read in the code on 2026-11-19)

| Part | State |
|---|---|
| `HumanInTheLoopMiddleware` | Installed with langchain 1.5.0. Pauses before a tool runs. Decisions: approve, edit, reject, respond. Needs a checkpointer. |
| Checkpointer | SQLite (`agent_state.db`, `AsyncSqliteSaver`). A paused run can survive a restart. |
| AG-UI adapter | `ag-ui-langgraph==0.0.47`. The source has interrupt names (`RunFinishedInterruptOutcome`, `resume`). **Not verified to work with our middleware stack.** |
| `/chat` (`backend/routes/chat.py`) | Treats every `RUN_FINISHED` as "ok". Spends one chat quota per request. Saves the answer text in `messages`. |
| Page (`backend/static/app.js`) | Shows tool calls, text, errors. No pause card. No way to send a decision. |
| Compaction | `SummarizationMiddleware` at 30,000 tokens, keeps 8 messages. Hidden from the page. |

## Design decisions

| # | Decision | Why | Not chosen |
|---|---|---|---|
| 1 | Feedback first, as its own small PR. It records a correction and how the corrected answer was rated, with the run id, the quote and a note. | It needs no change to the agent or to the stream. It makes the test cases that the evidence gate and the citation check need. | Starting with pauses (more work, no data yet). |
| 2 | `ask_user` is a tool that raises `interrupt()` itself. Its payload holds the question and a short list of options. | The page can draw buttons for it. The docs call this a custom interrupt form. Free text stays possible (the `respond` style). | Prompt rule only (the page cannot tell a question from an answer). |
| 3 | `HumanInTheLoopMiddleware` is used only for `read_paper`, and only above a set number of papers. Decisions: approve, edit (change the paper list), reject. | It is the built-in fit for "approve before an expensive tool". Other tools stay automatic. | Pausing on every tool call (users give up). Writing our own approval code. |
| 4 | Reads never pause. Pauses happen only for ambiguity and cost. | A pause costs the person's time. | Pause on web or search tools. |
| 5 | **A pause has no time limit.** A person who comes back later finds the question again and answers it. A new message in the thread closes an open pause. | The owner decided: the person must be able to pick the conversation up where they left it. The new-message rule keeps the thread from being stuck. | An expiry of 30 minutes (the first version of this plan). |
| 6 | A resume checks that the thread belongs to the user, the same check as `/chat`. | Same privacy rule as today (a thread id under another user gives 404). | Trusting the thread id. |
| 7 | One question counts once against the chat quota. A resume is free. | The person asked once. | Counting every request. |
| 8 | The run record gets a new status, `paused`. It becomes `ok` or `error` when the run ends. | A paused run is not finished, and the trace must say so. | Saving "ok" at the first `RUN_FINISHED`. |
| 9 | The text of `ask_user` options is shown as plain text. No markdown, no links. | The question comes from the model. Document text can steer it (prompt injection). | Rendering markdown as for answers. |
| 10 | A cap on questions: at most 1 `ask_user` per question, and a counter in `/metrics`. | Too many questions make the app worse. The counter shows it. | No cap. |

## Design

### Part 1: feedback (no pause)

- **The person is asked for feedback at one moment only: after they corrected an answer and the agent answered again** (decided 2026-11-19). The person says an answer is wrong and writes what it should say. That is saved as a `wrong` flag and sent to the agent as the next message. Under the corrected answer the page asks once: fine, good or wrong. Nothing else asks. A typed correction in the chat box is not detected.
- New table `feedback`: `id`, `user_id`, `run_id`, `thread_id`, `kind` (`claim`, `citation`, `answer`), `source`, `heading`, `quote`, `verdict` (`wrong`, `fine`, `good`), `note`, `corrects_run_id` (on a verdict about a corrected answer: the run that was wrong), `created_at`. One Alembic migration (the next one after `0011_run_request_id`). A test fails if the model has no migration, as for other tables.
- `POST /feedback`: the body holds `run_id`, `kind`, the cited file and heading, the quote and a verdict. The route checks that the run belongs to the user.
- Page: one quiet link, "This is wrong", under each answer; the one question after a correction (it returns after a reload). Per-citation buttons are not built.
- Privacy: a feedback row holds a quote of the user's own paper. It is deleted with the user, and it never leaves the machine.
- Use: `python -m eval.from_feedback` writes one case per correction (question, bad answer, correction, outcome) into an eval file. That file feeds the evidence gate and the citation check.

### Part 2: `ask_user` (pause and resume)

```
question --> agent --> ask_user(question, options)
                          |  interrupt(): state saved in the checkpointer
                          v
              RUN_FINISHED (outcome: interrupt)  --> page shows a card
                          |
        person picks an option or types an answer
                          v
              POST /chat with resume   --> agent continues with the answer as the tool result
```

- The tool lives in `agent/tools.py`. It takes `question` (short) and `options` (0 to 4 short strings).
- `/chat` accepts the resume form of `RunAgentInput`. It finds the paused thread, checks the owner, then streams the rest of the run.
- The prompt gets one sentence: ask only when the question fits several documents or has no clear target, and only once.
- Page: a card with the question and buttons, plus a text box. After a reload, the card comes back from the saved pause.

### Part 3: approval for `read_paper` (later)

- `HumanInTheLoopMiddleware(interrupt_on={"read_paper": ...})` with `allowed_decisions: approve, edit, reject`.
- It pauses once per model turn by default, so the person approves the whole list of papers at once. The docs also describe a per-call mode, which we do not need.
- Trigger: more than `HITL_READER_LIMIT` papers in one turn (default 3). Below that, readers start at once.
- Build this only after the `read_paper` baseline numbers exist. Without them we cannot say if the limit is right.

## Tests

Spike (before Part 2 is built; also decides if the plan is sound):
1. Pause, restart the server, resume: the answer is right.
2. Reject and edit decisions behave as the docs say.
3. A second resume of the same pause is refused.
4. User B cannot resume user A's thread (404).
5. **Long thread:** answer an `ask_user` question, push the thread past 30,000 tokens so the summary runs, then ask a follow-up. The agent must still use the answer. This tests compaction together with a pause.
6. **Pause during summarization:** a pause raised in the same turn as a summary does not lose the pending tool call.
7. A person who returns later (page reload) finds the open question with its buttons and can answer it. A new message closes it and runs normally. (There is no expiry.)
8. Quota: one question plus one resume spends one chat quota.
9. The run record shows `paused`, then `ok`.

Measurements before any default changes:
- **Ambiguity set:** 10 questions that fit several papers. Compare the current behavior against `ask_user` on correctness and wasted tokens.
- **Fatigue:** share of runs that pause. It should stay low (set the limit after the first numbers).
- **Feedback:** flags per 100 answers, and how many are real errors after reading them.
- **Cost:** extra tokens and seconds per paused run.

All tests that use the model are marked as such and do not run in CI. DeepSeek credits are spent only with the owner's approval.

## Branch tree

```
main
 +-- integration/hitl                   the only branch that may PR into main (opened last)
      |-- feat/hitl-feedback            Part 1: table, route, page flag, from_feedback
      |-- feat/hitl-spike               the spike tests above; may end as a write-up and a "no-go"
      |-- feat/hitl-ask-user            Part 2: tool, resume in /chat, run status, page card
      +-- feat/hitl-read-paper          Part 3: only after the baseline gate
```

Rules (same as the Qdrant series): draft PRs, merge commits only, bottom-up, nothing merged without an explicit go from the owner. Each PR body has a design decisions table.

## Risks

1. **The adapter may not support our stack.** The interrupt names exist in `ag-ui-langgraph`, but I have not seen a pause work with our middleware (Prefetch, summarization, tool limits). The spike answers this. If it fails, the fallback is a plain-text question and a `/chat` field that sends the choice as the next message. That loses the saved pause but keeps most of the value.
2. **Page work is the largest cost.** The card, the resume call and the reload case all need code and tests in plain JavaScript.
3. **Accounting and the trace.** `/chat` today ends every run as "ok" and counts quota per request. Decisions 7 and 8 change both.
4. **One process.** A pause is stored in SQLite, so a restart is fine. The ingest lock and startup cleanup still assume one process (see the Qdrant PR).
5. **Prompt injection.** Document text could make the agent ask a misleading question. Decision 9 limits the damage.
6. **Fatigue.** Decision 10 caps it. The metric shows if the cap is wrong.
7. **Streaming.** A pause ends the stream. The page must show the partial text and the card together.

## Open decisions (defaults in brackets)

- D-a Feedback verdicts: **answered**: `wrong`, `fine`, `good`, asked only after a correction (owner).
- D-b Pause expiry: **answered, no expiry** (owner, 2026-11-19).
- D-c `HITL_READER_LIMIT` [3, set after the baseline].
- D-d Where the feedback flag appears: **answered for now**: on the answer only; per-citation buttons later.
- D-e If the spike fails: use the plain-text fallback, or stop [fallback].

## Not verified

- Whether DeepSeek's summary keeps the person's answer on a long thread (needs a live test).
- A pause from `HumanInTheLoopMiddleware` (H4): it closes through another graph node than `ask_user`.
- Whether the real model asks when it should (the ambiguity set).

Verified by the spike and PR #36: the adapter and our middleware work together; the resume shape of `RunAgentInput` in 0.0.47 (`resume=[{interruptId, status, payload}]`); a pending tool call survives a summary (scripted); the page restores the question after a reload (real Chrome, fake server).
