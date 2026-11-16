"""Answer-level eval: the agent (agent/graph.py) versus one-shot answer() (app/inference.py) over eval/qa.jsonl.

Run:  python -m eval.agent_run --owner <username> [--limit N]     (calls the DeepSeek API: about 2 calls per question for the agent)

An answer is correct if its text contains ALL of the row's `answer_contains` strings (NFKC, lowercased,
whitespace-collapsed). That is a strict, cheap proxy with no LLM judge: a right answer worded differently
("210 high-grade and 75 low-grade") counts as wrong, so read the disagreements, do not trust the totals blindly.
"""
import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import build_agent
from app.inference import answer
from app.retrieve import retrieve
from eval.run import QA, norm, owner_id, pct


def correct(text: str, row: dict) -> bool:
    return all(norm(a) in norm(text) for a in row["answer_contains"])


def usage(messages) -> tuple[int, int]:
    ai = [m.usage_metadata for m in messages if isinstance(m, AIMessage) and m.usage_metadata]
    return sum(u["input_tokens"] for u in ai), sum(u["output_tokens"] for u in ai)


async def run_agent(agent, row: dict, i: int, owner: int) -> dict:
    t = time.perf_counter()
    out = await agent.ainvoke({"messages": [HumanMessage(row["q"])]}, {"configurable": {"thread_id": f"q{i}", "user_id": owner}})
    msgs = out["messages"]
    tools = [m.name for m in msgs if isinstance(m, ToolMessage)]
    tokens_in, tokens_out = usage(msgs)
    return {"text": msgs[-1].text, "s": time.perf_counter() - t, "tools": tools, "tin": tokens_in, "tout": tokens_out}


def run_oneshot(row: dict, owner: int) -> dict:
    t = time.perf_counter()
    return {"text": answer(row["q"], owner=owner).text, "s": time.perf_counter() - t}


def summary(name: str, results: list[dict], ok: list[bool]) -> None:
    lat = sorted(r["s"] for r in results)
    line = f"{name:<9} correct {sum(ok):>2}/{len(ok)}  p50 {pct(lat, .5):5.1f}s  p95 {pct(lat, .95):5.1f}s"
    if "tools" in results[0]:
        n = [len(r["tools"]) for r in results]
        line += (f"  tool calls/q {sum(n) / len(n):.1f}  tokens in/out per q "
                 f"{sum(r['tin'] for r in results) // len(n)}/{sum(r['tout'] for r in results) // len(n)}")
    print(line)


async def main(limit: int | None, owner: int, qa: Path = QA, skip_oneshot: bool = False) -> None:
    rows = [json.loads(line) for line in qa.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]
    retrieve("warm-up", owner=owner)  # first call loads the reranker; keep it out of the latencies
    agent = build_agent(InMemorySaver())
    shot, agt = [], []
    for i, row in enumerate(rows):
        shot.append(None if skip_oneshot else run_oneshot(row, owner))  # one-shot answers cannot combine papers: skip it for cross-paper files
        agt.append(await run_agent(agent, row, i, owner))
        one = "" if shot[-1] is None else f"oneshot={'ok ' if correct(shot[-1]['text'], row) else 'MISS'} "
        print(f"{i + 1:>2}/{len(rows)} {one}"
              f"agent={'ok ' if correct(agt[-1]['text'], row) else 'MISS'} {agt[-1]['s']:5.1f}s tools={agt[-1]['tools']}  {row['q'][:60]}", flush=True)
    ok_agt = [correct(r["text"], row) for r, row in zip(agt, rows, strict=True)]
    print()
    if skip_oneshot:
        summary("agent", agt, ok_agt)
        print("tools used:", dict(Counter(t for r in agt for t in r["tools"])))
        wrong = [i for i, ok in enumerate(ok_agt) if not ok]
        print(f"\nagent wrong: {len(wrong)}" + "".join(f"\n  - {rows[i]['q']}  (want {rows[i]['answer_contains']})" for i in wrong))
    else:
        ok_shot = [correct(r["text"], row) for r, row in zip(shot, rows, strict=True)]
        summary("one-shot", shot, ok_shot)
        summary("agent", agt, ok_agt)
        print("tools used:", dict(Counter(t for r in agt for t in r["tools"])))
        for label, a, b in (("agent right, one-shot wrong", ok_agt, ok_shot), ("one-shot right, agent wrong", ok_shot, ok_agt)):
            diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x and not y]
            print(f"\n{label}: {len(diff)}" + "".join(f"\n  - {rows[i]['q']}" for i in diff))
        both = [i for i, (x, y) in enumerate(zip(ok_agt, ok_shot, strict=True)) if not x and not y]
        print(f"\nboth wrong: {len(both)}" + "".join(f"\n  - {rows[i]['q']}  (want {rows[i]['answer_contains']})" for i in both))
    out = "eval/agent_run_answers.json" if qa == QA else f"eval/agent_run_answers.{qa.stem}.json"  # another question file must not overwrite the default one
    with open(out, "w", encoding="utf-8") as f:  # for reading the actual answers behind the misses
        json.dump([{"q": r["q"], "want": r["answer_contains"], "oneshot": s["text"] if s else None, "agent": a["text"], "tools": a["tools"]}
                   for r, s, a in zip(rows, shot, agt, strict=True)], f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--owner", required=True, help="username whose library is evaluated")
    p.add_argument("--qa", type=Path, default=QA, help="question file (jsonl with q and answer_contains); default eval/qa.jsonl")
    p.add_argument("--skip-oneshot", action="store_true", help="run only the agent (for questions that need several papers)")
    args = p.parse_args()
    asyncio.run(main(args.limit, owner_id(args.owner), args.qa, args.skip_oneshot))
