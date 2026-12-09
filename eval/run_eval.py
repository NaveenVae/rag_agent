"""Evaluate retrieval and compare the three engines on the same questions.

    uv run python eval/run_eval.py                      # everything
    uv run python eval/run_eval.py --retrieval-only     # cheap: embeddings only
    uv run python eval/run_eval.py --engines scratch,rag --limit 5

Metrics
  Retrieval (hybrid search on the raw question):
    hit@1, hit@3, hit@5 - an evidence string appears in the top-k chunks
    MRR                 - mean reciprocal rank of the first chunk containing the evidence
  Answers (per engine, graded by an LLM judge against the reference answer):
    correct    - the answer matches the reference; for unanswerable questions,
                 the engine correctly says the docs don't contain the answer
    grounded   - every claim is supported by the passages the answer cites
    cited      - the answer contains at least one [n] citation (answerable only)
    tool calls, latency
It uses a separate data dir (eval/.data) so your real documents are untouched.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", str(ROOT / "eval" / ".data"))

from app import llm  # noqa: E402
from app.agents.registry import ENGINES, get_engine  # noqa: E402
from app.ingestion.pipeline import ingest_file  # noqa: E402
from app.retrieval.hybrid import get_retriever  # noqa: E402

JUDGE_PROMPT = """\
You are grading a question-answering system that answers from a private document set.

Question: {question}
Reference answer: {reference}
System answer: {answer}

Passages the system cited:
{sources}

Grade two things and reply with JSON only: {{"correct": 0 or 1, "grounded": 0 or 1, "reason": "..."}}
- correct: 1 if the system answer contains the key facts of the reference answer (wording may differ, \
extra correct detail is fine). If the reference is "UNANSWERABLE", correct=1 only if the system says \
the documents don't contain this information instead of inventing an answer.
- grounded: 1 if every factual claim in the system answer is supported by the cited passages \
(or the answer makes no factual claims, e.g. a correct refusal). 0 if anything is unsupported \
or no passages were cited for factual claims.
"""


def load_dataset(limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / "eval" / "dataset.jsonl").read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def ingest_samples() -> None:
    retriever = get_retriever()
    if retriever.store.count():
        return
    for f in sorted((ROOT / "samples").glob("*")):
        info = ingest_file(f, retriever=retriever)
        print(f"  ingested {info.doc_name} ({info.num_chunks} chunks)")


def eval_retrieval(rows: list[dict]) -> dict:
    retriever = get_retriever()
    hits = {1: 0, 3: 0, 5: 0}
    rr = []
    answerable = [r for r in rows if r["evidence"]]
    for r in answerable:
        results = retriever.search(r["question"], k=5)
        rank = next((i for i, h in enumerate(results, 1) if r["evidence"] in h.chunk.text), None)
        for k in hits:
            hits[k] += bool(rank and rank <= k)
        rr.append(1 / rank if rank else 0.0)
    n = len(answerable) or 1
    return {**{f"hit@{k}": v / n for k, v in hits.items()}, "mrr": statistics.mean(rr) if rr else 0.0}


async def run_engine(engine_name: str, row: dict) -> dict:
    engine = get_engine(engine_name, get_retriever())
    answer, citations, tool_calls, error = "", [], 0, None
    start = time.perf_counter()
    async for ev in engine.astream(row["question"], []):
        if ev["type"] == "token":
            answer += ev["text"]
        elif ev["type"] == "tool_call":
            tool_calls += 1
        elif ev["type"] == "citations":
            citations = ev["citations"]
        elif ev["type"] == "error":
            error = ev["message"]
    return {
        "answer": answer.strip(),
        "citations": citations,
        "tool_calls": tool_calls,
        "latency": time.perf_counter() - start,
        "error": error,
    }


def judge(row: dict, result: dict) -> dict:
    sources = "\n\n".join(f"[{c['n']}] {c['text']}" for c in result["citations"]) or "(none)"
    prompt = JUDGE_PROMPT.format(
        question=row["question"],
        reference=row["answer"] or "UNANSWERABLE",
        answer=result["answer"] or "(empty)",
        sources=sources,
    )
    raw = llm.chat([{"role": "user", "content": prompt}], temperature=0, response_format={"type": "json_object"})
    try:
        verdict = json.loads(raw)
        return {"correct": int(verdict["correct"]), "grounded": int(verdict["grounded"]), "reason": verdict.get("reason", "")}
    except (json.JSONDecodeError, KeyError, ValueError):
        return {"correct": 0, "grounded": 0, "reason": f"unparseable judge output: {raw[:200]}"}


async def eval_engines(rows: list[dict], engines: list[str]) -> dict:
    summary, details = {}, []
    for name in engines:
        print(f"\n▶ {name}")
        scored = []
        for row in rows:
            result = await run_engine(name, row)
            verdict = await asyncio.to_thread(judge, row, result)
            ok = "✓" if verdict["correct"] else "✗"
            print(f"  {ok} {row['id']:<6} tools={result['tool_calls']} {result['latency']:.1f}s  {verdict['reason'][:80]}")
            scored.append({**row, "reference": row["answer"], **result, **verdict, "engine": name})
        answerable = [s for s in scored if s["evidence"]]
        summary[name] = {
            "correct": statistics.mean(s["correct"] for s in scored),
            "grounded": statistics.mean(s["grounded"] for s in scored),
            "cited": statistics.mean(bool(s["citations"]) for s in answerable) if answerable else 0.0,
            "avg_tool_calls": statistics.mean(s["tool_calls"] for s in scored),
            "avg_latency_s": statistics.mean(s["latency"] for s in scored),
            "by_type": {
                t: statistics.mean(s["correct"] for s in scored if s["type"] == t)
                for t in sorted({s["type"] for s in scored})
            },
        }
        details.extend(scored)
    return {"summary": summary, "details": details}


def print_table(retrieval: dict, engines: dict | None) -> None:
    print("\nRetrieval (hybrid):  " + "  ".join(f"{k}={v:.2f}" for k, v in retrieval.items()))
    if not engines:
        return
    cols = ["correct", "grounded", "cited", "avg_tool_calls", "avg_latency_s"]
    print(f"\n| engine | {' | '.join(cols)} |\n|---|{'---|' * len(cols)}")
    for name, m in engines["summary"].items():
        print(f"| {name} | " + " | ".join(f"{m[c]:.2f}" for c in cols) + " |")
    print()
    for name, m in engines["summary"].items():
        print(f"{name} correct by type: " + ", ".join(f"{t}={v:.2f}" for t, v in m["by_type"].items()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--engines", default="rag,scratch,langgraph")
    p.add_argument("--limit", type=int)
    p.add_argument("--retrieval-only", action="store_true")
    args = p.parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    unknown = set(engines) - set(ENGINES)
    if unknown:
        sys.exit(f"Unknown engines: {unknown}")

    rows = load_dataset(args.limit)
    print(f"Eval data dir: {os.environ['DATA_DIR']}")
    ingest_samples()

    retrieval = eval_retrieval(rows)
    results = None if args.retrieval_only else asyncio.run(eval_engines(rows, engines))
    print_table(retrieval, results)

    out = ROOT / "eval" / "results.json"
    out.write_text(json.dumps({"retrieval": retrieval, **(results or {})}, indent=2, ensure_ascii=False))
    print(f"\nWrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
