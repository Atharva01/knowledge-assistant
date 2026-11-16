# Sub-agents: results

## Baseline: the single agent on cross-paper questions (2026-11-16)

Questions: [eval/cross_paper.jsonl](../../eval/cross_paper.jsonl), 8 rows, each needs facts from two papers (three chest X-ray papers plus one general survey).
Library: user `evaluser`, 158 chunks (CXR-CML 19, Patch-CLIP 63, Towards Robust 16, Review 60).
Command: `python -m eval.agent_run --owner evaluser --qa eval/cross_paper.jsonl --skip-oneshot`. Strict substring grading, temperature 0.

| | First run | After fixing Q4 |
|---|---|---|
| Correct | 6/8 | 7/8 |
| p50 / p95 latency | 5.7s / 8.0s | 5.7s / 8.4s |
| Tool calls per question | 3.1 | 2.8 |
| Tokens in / out per question | 11,506 / 657 | 10,507 / 583 |

- Q4's first key (16,953) was wrong: Patch-CLIP also says 16,000 for the subset it used, so the agent's answer was defensible. The question was reworded.
- Q1 is a real miss on both runs: the agent found Patch-CLIP's 212,000, then said the Towards Robust paper gives no count, although it says 250,000 in Materials and methods. It used 5 to 6 tool calls (cap 4) without finding it.
- Questions that used 4 or more tool calls: Q1, Q2, Q3 in the second run.

Gate (default thresholds: wrong on 2+ of 8, or the cap hit on 3+ of 8): borderline. Decision: **go**, because a reader per paper removes the shared 4-call budget that Q1 ran into. 8 questions is a small sample.
