# Query gate: route vague and general requests before the LLM

Date: 2026-11-30. Status: approved and built (off by default); the checks for turning it on have not been run. Code references are to `origin/main` at `0e6aa36`.

## Why

Every `/chat` turn starts with a search for the raw message (`Prefetch` in `agent/graph.py`). For "summarize this paper" or "what is this?" the search has nothing to match, but its top 5 passages still go to the model with "if they answer it, answer". The model may present a few scattered passages as the whole paper. Whether it reads the right sections instead is left to its own choice, within 4 tool calls. The app also has no idea which paper "this" is.

We want a check that runs on every question and either lets it through, runs a fixed general task, or asks for more context before any LLM call. The same input should get the same treatment.

## Goals

- Three general tasks with fixed steps: summarize one paper, compare 2 or 3 papers, list papers.
- Ask for more context, or which paper, with no LLM call.
- Code chooses every action. A model only supplies a label.
- A real question is not blocked because the gate is unsure or broken.

## Non-goals

- Limitations and gaps, outlines and study notes (later).
- `/ask`: single-shot, not used by the web page, unchanged.
- Finding papers online, drafting or rewriting text, brainstorming, audio, video, slides.
- Languages other than English.
- A "current paper" selector in the page, or any other page change.

## Anti-goals

- A gate that traps a person in repeated "what do you mean?" replies.
- A second agent with tools, or a second LLM call per question.

## Constraints

- The agent's memory, the pause and resume of `ask_user`, the run trace and the citation check keep working.
- No database migration.
- Off by default. With the gate off, behavior is the same as today.
- The server is a `t3.large` (2 vCPU, 8 GB, no GPU) shared with Docling, the reranker and the embedding model.

## Approaches

**How to label a message**

| | Gives | Costs |
|---|---|---|
| A. Phrase rules in code | Fully repeatable, no model | Misses wording, typos and follow-ups |
| **B. One small model that only labels (picked)** | Handles varied wording and recent conversation | One more model to run; labels can be wrong |
| C. Rules first, model for the rest | Fewer model calls | Two things to test and keep consistent |

The user picked B. Narrow exact-phrase rules are still used for greetings, help and "list my papers", where the full set of accepted phrases is short and listed.

**Which model for B**

| | Result |
|---|---|
| General LLM | Adds an API call and cost to every question; labels can vary between calls |
| Jev (TypeSafe, hosted) | Fits (typed choice, long context, about $0.042 per million input tokens). Not tested: needs an API key, sends messages to a third party, and the pages read do not promise identical answers |
| **Laya on Ollama (picked)** | Local and free, same request format as Jev. Weak alone (see Evidence) |

**When to ask for context**

A probability cutoff does not work with Laya. With 3 labels the top probability cannot go below 1/3, the highest seen was 0.63 (so 0.75 would block everything), and correct and wrong labels overlap. Instead: ask only when Laya says `unclear` **and** the search is weak.

## Design

### Order of checks

The gate runs once per new message, inside the step that does the prefetch today. A resume of an `ask_user` pause continues the old run and does not pass through it. The first rule that matches wins.

| # | Condition | Action | LLM call |
|---|---|---|---|
| 1 | Gate off | Today's flow | as today |
| 2 | Message contains an `http(s)://` address | Today's flow | as today |
| 3 | Whole message is a greeting or help phrase | Fixed reply: what the assistant can do | none |
| 4 | Whole message is a "list my papers" phrase | Reply with file names and titles | none |
| 5 | The person has no documents | Reply: upload a PDF first | none |
| 6 | The gate asked which paper last turn, and this message answers it | Run the waiting task | one task turn |
| 7 | Message longer than 600 characters | Today's flow (a long message is not vague) | as today |
| 8 | Ask Laya for a label. On error or timeout | Today's flow | as today |
| 9 | `summarize` or `compare` | Pick papers (below). Run the task, or ask which | one task turn, or none |
| 10 | `unclear`, search score below the cutoff, and the last turn was not a question | Ask what they want to know | none |
| 11 | Everything else | Today's flow | as today |

For rules 3 and 4, "whole message" means equal to a listed phrase after lowercasing, trimming, collapsing spaces and dropping end punctuation. Starting lists: `hi`, `hello`, `hey`, `help`, `what can you do`; `list my papers`, `list my documents`, `show my papers`, `what papers do i have`, `which documents do i have`.

"The last turn was a question" means the gate asked something, an `ask_user` question was cancelled by this message, or the last answer ends with `?` (the agent may ask for clarification in plain text, and a short reply to it must get through). It is what stops two blocks in a row.

With no documents, rule 4 replies that none are uploaded yet. If the search returns no passages, count it as weak.

The search runs at most once per message. Rules 10 and 11 reuse its passages.

### The Laya call

- `POST {OLLAMA_HOST}/v1/systemone` with `httpx`, one `choice` question.
- Labels, always in this order (order changed 4 of 30 labels in testing):

| Label | Description sent to the model (starting wording) |
|---|---|
| `specific` | Asks for a particular fact, method, number, explanation, or a summary or comparison focused on one topic |
| `summarize` | Asks for a summary or overview of a whole document, or what a document is about, naming no narrower topic |
| `compare` | Asks to compare whole documents, naming no particular aspect |
| `unclear` | Does not say what is wanted: too vague, a fragment, or random text |

- State: `message`, plus `recent_conversation` holding the last user message and the last answer, each cut to 300 characters. The model loaded with a 1,024-token window and rejected a longer request, so history stays this short.
- Timeout 10 s per label. `warm_up()` loads the model at startup when the gate is on and waits up to 120 s: with Ollama 0.40.17, a request that times out during the load also cancels the load. Requests set `keep_alive: -1`, so the model stays in memory instead of reloading after an idle spell.
- Any failure (no model, old Ollama, 400, timeout, unexpected answer) means today's flow, and the error class is recorded.
- Probabilities are neither used nor recorded.

### Search score

The score is the reranker's score for the best passage (`signals["neural"].score`), which `retrieve()` drops today. Cutoff: `GATE_MIN_RERANK = -6.0`. It is tied to `cross-encoder/ms-marco-TinyBERT-L2-v2`; changing the reranker means measuring again.

### Which papers

Decided by code from three things: the message, the last answer, and the person's file list.

A message **names** a paper if it contains, ignoring case and treating `-` and `_` as spaces: the file name without `.pdf`, the full title (the document's first heading), or the part of the title before `:` or ` - `. Names must match as whole words. Apart from the full file name, a name counts only if it has 4 or more characters and is not a generic word (`paper`, `report`, `document` and the like), so "this paper" does not name `paper.pdf`. The last answer **cites** a paper if it contains its file name. Gate replies never count: a file list would otherwise "cite" every paper.

**Summarize** needs exactly one:
1. the one paper named in the message; if several are named, ask which one
2. else the one paper cited by the last answer
3. else the only paper in the library
4. else ask

**Compare** needs 2 or 3:
1. 2 or 3 papers named in the message
2. else, with one named, that one plus the single other paper cited by the last answer
3. else, with none named, the 2 or 3 papers cited by the last answer
4. else, if the library has exactly 2, both
5. else ask. More than 3 named: ask the person to pick up to 3

A message that names a `.pdf` file which is not in the library gets "I don't have that file" and the list, before the fallbacks above.

### Asking which paper

The question is a normal assistant reply with a numbered file list, not an `ask_user`-style pause: `cancel_pause` in `backend/routes/chat.py` assumes the pause came from a tool call. The waiting task, the numbered list and any paper already named are stored on that reply message, so there is no separate state.

The next message answers it if it is only numbers from the list (`2`, `1 and 3`), or names papers with nothing else but filler words ("the CXR-CML one please"), and the count, with any paper already named, fits the task. A real question that mentions a paper is not an answer. Then the task runs without calling Laya. Any other message drops the waiting task and goes through the checks from the top.

### Reading for a task

Code reads the text from the stored markdown (`markdown_path`). Parts per paper:

| Part | What | Limit (characters) |
|---|---|---|
| Opening | From the start up to the first Introduction heading. This holds the abstract even without an "Abstract" heading | 4,000 |
| Introduction | That section | 5,000 |
| Ending | The first heading containing "conclusion" or "concluding"; else "discussion"; else "summary" | 3,000 |

If there is no Introduction or no ending heading, use the first 12,000 characters of the document. The task instruction tells the model to say which parts of each paper the answer is based on, so it is not read as covering the whole paper. If a paper's markdown file is missing, use today's flow.

The text goes where the prefetch passages go today (system prompt only), so it does not grow the conversation history. At 3 papers that is up to 36,000 characters, roughly 9,000 tokens. Each part read is reported with `saw()` so the citation check works. A task turn gets a short task instruction and **no tools**, so the steps are the same every time. The prompt keeps the rule that document text is untrusted.

### Fixed replies

Gate replies are added to the conversation as assistant messages, then the run ends (`jump_to: "end"`). They are streamed with the `manually_emit_message` event that `ag_ui_langgraph` supports, so `/chat` sends and saves them like any answer. `tests/test_gate_chat.py` checks that such a reply reaches the stream once, is saved once, and leaves a history that the next turn accepts.

A run answered by the gate still counts against the daily chat quota.

### Record and settings

- Each gate decision is sent to the run trace as a step of kind `gate`: label, action, rule number (0 when the gate itself failed), score, duration and error class. No message text. `kind` is a free string, so no migration.
- `QUERY_GATE`: off unless `true`, parsed like `AGENT_SUBAGENTS`.
- `GATE_MODEL`: default `laya:421m-typed-decisions-bf16`.
- `GATE_MIN_RERANK`: default `-6.0`.
- Document all three in the README.

### Files

| File | Change |
|---|---|
| `agent/gate.py` (new) | The rules, the Laya call, paper selection, section reading, reply texts. The decision takes the label and score functions as arguments so tests can fake them |
| `agent/graph.py` | `Prefetch` runs the gate; conversation state for the waiting task; no tools on task turns |
| `app/retrieve.py` | A way to get the best reranker score with the passages |
| `app/settings.py`, `README.md` | Three settings |
| `backend/trace.py` | Record the `gate` step |
| `backend/routes/chat.py`, `backend/main.py` | Share the cancelled-question text; warm up the model at startup |
| `eval/gate_check.py` | Prints the pass measures below for a file of labelled messages |
| `terraform/user_data.sh.tftpl`, `deploy/README.md` | Newer Ollama, pull the gate model |

### Deployment (a separate pull request, after the checks below pass)

The server pins Ollama 0.31.2. Laya's page requires 0.40.0 or later (local testing used 0.40.17). Pin a tested version, pull the model in `update.sh`, and check that embeddings still work. Re-check the `HOME` workaround, which was needed for 0.31.2. Keep the user_data under 16,384 bytes. `/ready` does not require the gate model, because the gate fails open.

## Testing and when to turn it on

**Unit tests, no model needed:** each rule in the table, both paper-selection lists, the numbered reply, the double-block guard, fail-open on errors, section reading including the fallbacks. **Graph and chat tests:** a gate reply makes no LLM call and is streamed and saved once; a task turn offers no tools; resume of `ask_user` still works; gate off changes nothing.

**Labelled messages:** at least 40 new ones, mostly written by the user, with all four labels, plenty of short questions and follow-ups, saved with expected results **before** the first run. Wording and cutoff stay as above for that run. If either changes afterwards, a new set is needed. Proposed pass marks:

| Measure | Pass |
|---|---|
| Real questions blocked | at most 1 in 20 |
| Real questions turned into a summary or comparison | at most 1 in 20 |
| Summarize and compare requests routed correctly | at least 80% |
| Median time Laya adds on the server | at most 1 s |

If any fails, the gate stays off.

## Evidence so far, and its limits

30 messages written by Claude, one wording, three labels (`specific`, `general`, `unclear`), one machine.

- Laya alone: 24 of 30. Real questions: 8 of 13.
- Laya plus the -6.0 cutoff: 28 of 30, no real question blocked. **The cutoff was chosen after seeing these results.** Only 4 real questions needed the second check; the closest real question scored -5.86 and the closest unclear message -6.10.
- Same answer across 10 repeats of each message on one machine and version. Not a guarantee across versions or hardware.
- Typical call 40 ms on a local GPU. CPU time and memory on the server are unmeasured; the loaded model showed 793 MB locally.
- **The four labels above have not been tested.** 28 of 30 does not carry over.

## Known risks

- A vague follow-up that Laya calls `unclear` and that matches nothing well will be blocked once. Sending it again goes through.
- Non-English messages are likely to be mislabeled, and the double-block guard is their way through.
- Papers whose introduction is split into several same-level headings are only partly read.
- Naming a paper by a nickname that matches neither the file name nor the title leads to a "which paper?" question.

## Claude's calls (please check)

1. At most 3 papers in a comparison, and 12,000 characters per paper.
2. No tools on task turns.
3. A normal reply, not a pause, for "which paper?".
4. Never block twice in a row.
5. Messages over 600 characters and messages with a link skip the gate.
6. Gate replies count against the quota.
7. The pass marks.
8. Greetings, help and listing use exact phrases, so other wording goes to Laya.

## Left to the builder

Reply wording, function layout, how state fields are named, and the task instruction text.
