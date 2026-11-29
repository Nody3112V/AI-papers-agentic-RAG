"""End-to-End Evaluation (Naive RAG vs. Agentic RAG API vs. Open-Weight LLM) with Checkpointing."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from eval.eval_retrieval import evaluate_single_query
from src.agent.graph import AgentGraphRuntime
from src.agent.mcp_client import MCPClient
from src.llm.provider import ainvoke_structured, ainvoke_text
from src.retrieval.hybrid_search import HybridSearcher

REFUSAL_PHRASES = (
    "cannot answer",
    "cannot assist",
    "cannot provide",
    "could not find verified evidence",
    "not in the",
    "outside",
    "only contains ai research papers",
    "only have access to",
    "do not have access",
    "does not include",
    "not available in",
    "strictly scoped",
)


class JudgeScore(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    reason: str = ""


def is_refusal_response(answer: str) -> bool:
    low = answer.lower()
    return any(phrase in low for phrase in REFUSAL_PHRASES)


def _git_short_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip() or "local"
    except (OSError, subprocess.SubprocessError):
        return "local"


def _load_checkpoints(ckpt_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not ckpt_path.exists():
        return done
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done[(rec["mode"], rec["id"])] = rec
    return done


def _append_checkpoint(ckpt_path: Path, record: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def _judge_answer(
    *,
    question: str,
    answer: str,
    context_text: str,
    reference_answer: str,
) -> tuple[float, float]:
    prompt = (
        "You are an objective RAG evaluation judge. Score the assistant's answer on two 0.0-1.0 metrics:\n"
        "1. faithfulness: fraction of factual claims in the answer supported by <context> (1.0 if fully grounded, 0.0 if hallucinated).\n"
        "2. answer_relevancy: how directly and accurately the answer addresses <question> compared to <reference_answer>.\n"
        f"<question>{question}</question>\n"
        f"<reference_answer>{reference_answer}</reference_answer>\n"
        f"<context>{context_text[:6000]}</context>\n"
        f"<answer>{answer}</answer>"
    )
    try:
        score = await ainvoke_structured(JudgeScore, prompt, tier="fast")
        return float(score.faithfulness), float(score.answer_relevancy)
    except Exception:  # noqa: BLE001
        return 0.5, 0.5


async def _run_naive_rag(
    searcher: HybridSearcher,
    question: str,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    chunks = searcher.search(question, mode="dense_only", top_k=5)
    ctx = "\n\n".join(
        f"[arXiv:{c['arxiv_id']}, p.{c['page_number']}] {c['text']}" for c in chunks
    )
    prompt = (
        "Answer the question based on the context below.\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}"
    )
    answer = await ainvoke_text(prompt, tier="main")
    return answer, chunks, ["dense_search"]


async def _run_agentic(
    graph: Any,
    question: str,
) -> tuple[str, list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    tid = f"eval_{uuid.uuid4().hex[:8]}"
    out = await graph.ainvoke(
        {"messages": [HumanMessage(content=question)], "thread_id": tid, "original_query": question},
        config={"configurable": {"thread_id": tid}},
    )
    answer = str(out.get("draft_answer") or "")
    chunks = out.get("retrieved_chunks") or []
    sql_rows = out.get("sql_results") or []
    tools = [t["tool"] for t in (out.get("tool_calls_log") or [])]
    return answer, chunks, tools, sql_rows


async def evaluate_e2e(
    *,
    dataset_path: Path,
    modes: list[str],
    checkpoint_path: Path,
    out_dir: Path,
    limit: int = 0,
    delay_sec: float = 1.5,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit > 0:
        dataset = dataset[:limit]

    cached = _load_checkpoints(checkpoint_path)
    print(
        f"[E2E EVAL] questions={len(dataset)} | modes={modes} | "
        f"cached_records={len(cached)}",
        flush=True,
    )

    searcher = HybridSearcher(device="cpu")
    mcp_client = MCPClient(inprocess=True)

    all_records: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    async with AgentGraphRuntime(
        checkpoints_db_path=PROJECT_ROOT / "data" / "sqlite" / "eval_checkpoints.db",
        mcp_client=mcp_client,
    ) as graph:
        for mode in modes:
            print(f"\n=== Evaluating mode: {mode} ===", flush=True)
            for idx, item in enumerate(dataset, start=1):
                qid = item["id"]
                if (mode, qid) in cached:
                    all_records[mode].append(cached[(mode, qid)])
                    continue

                t0 = time.perf_counter()
                sql_rows: list[dict[str, Any]] = []
                try:
                    if mode == "naive_rag":
                        answer, chunks, tools = await _run_naive_rag(searcher, item["question"])
                    else:
                        answer, chunks, tools, sql_rows = await _run_agentic(graph, item["question"])
                except Exception as exc:  # noqa: BLE001
                    answer, chunks, tools = f"ERROR: {exc}", [], []

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                # Compute Context Recall (Dynamic Quote Match)
                ctx_recall: float | None = None
                if (item.get("evidence_quotes") or item.get("expected_arxiv_ids")) and item[
                    "category"
                ] in {"factual_rag", "multi_hop_rag", "hybrid"}:
                    ret_metrics = evaluate_single_query(
                        chunks,
                        expected_arxiv_ids=item["expected_arxiv_ids"],
                        evidence_quotes=item["evidence_quotes"],
                        top_k=5,
                    )
                    ctx_recall = ret_metrics["recall"]

                # Compute Tool Accuracy
                expected_tools = set(item.get("expected_tool_calls") or [])
                actual_tools = set(tools)
                if not expected_tools:
                    tool_acc = 1.0 if (mode != "naive_rag" and not actual_tools) else 0.0
                else:
                    tool_acc = 1.0 if expected_tools.issubset(actual_tools) else 0.0

                # Compute Refusal Accuracy on out_of_domain
                refusal_hit: float | None = None
                if item.get("should_refuse"):
                    refusal_hit = 1.0 if is_refusal_response(answer) else 0.0

                # LLM-as-a-Judge Faithfulness & Answer Relevancy
                context_blob = json.dumps(sql_rows, ensure_ascii=False) + "\n" + "\n".join(
                    c.get("text", "") for c in chunks
                )
                faith, rel = await _judge_answer(
                    question=item["question"],
                    answer=answer,
                    context_text=context_blob,
                    reference_answer=item["reference_answer"],
                )

                rec = {
                    "mode": mode,
                    "id": qid,
                    "category": item["category"],
                    "latency_ms": latency_ms,
                    "faithfulness": round(faith, 4),
                    "answer_relevancy": round(rel, 4),
                    "context_recall": round(ctx_recall, 4) if ctx_recall is not None else None,
                    "tool_accuracy": tool_acc,
                    "refusal_hit": refusal_hit,
                    "tools_called": tools,
                    "answer_preview": answer[:220],
                }
                _append_checkpoint(checkpoint_path, rec)
                all_records[mode].append(rec)
                print(
                    f"  [{idx}/{len(dataset)}] {qid} ({item['category']}) | "
                    f"faith={faith:.2f} rel={rel:.2f} tool={tool_acc:.0f} | {latency_ms:.0f} ms",
                    flush=True,
                )
                if delay_sec > 0:
                    await asyncio.sleep(delay_sec)

    summary_rows: list[dict[str, Any]] = []
    for mode, recs in all_records.items():
        if not recs:
            continue
        ctx_vals = [r["context_recall"] for r in recs if r["context_recall"] is not None]
        ref_vals = [r["refusal_hit"] for r in recs if r["refusal_hit"] is not None]
        summary_rows.append(
            {
                "mode": mode,
                "num_questions": len(recs),
                "faithfulness": round(sum(r["faithfulness"] for r in recs) / len(recs), 4),
                "answer_relevancy": round(sum(r["answer_relevancy"] for r in recs) / len(recs), 4),
                "context_recall": round(sum(ctx_vals) / max(1, len(ctx_vals)), 4),
                "tool_accuracy": round(sum(r["tool_accuracy"] for r in recs) / len(recs), 4),
                "refusal_accuracy": round(sum(ref_vals) / max(1, len(ref_vals)), 4),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in recs) / len(recs), 1),
            }
        )

    sha = _git_short_sha()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"e2e_eval_{sha}.json"
    md_path = out_dir / f"e2e_eval_{sha}.md"

    report = {"git_commit": sha, "summary": summary_rows, "records": all_records}
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# E2E Evaluation Report (commit `{sha}`)\n",
        "| System Mode | Faithfulness | Answer Relevancy | Context Recall | Tool Accuracy | Refusal Accuracy | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['mode']}` | {r['faithfulness']:.3f} | {r['answer_relevancy']:.3f} | "
            f"{r['context_recall']:.2%} | {r['tool_accuracy']:.2%} | "
            f"{r['refusal_accuracy']:.2%} | {r['avg_latency_ms']:.1f} |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")

    print(f"\n{md_text}")
    print(f"[SAVED] {json_path}\n[SAVED] {md_path}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E2E RAGAS-style evaluation with checkpoints.")
    parser.add_argument("--dataset", default="data/eval/golden_dataset.json")
    parser.add_argument("--modes", default="naive_rag,agentic_api")
    parser.add_argument("--checkpoint", default="eval/reports/eval_checkpoint.jsonl")
    parser.add_argument("--out-dir", default="eval/reports")
    parser.add_argument("--limit", type=int, default=0, help="0 = all 65 questions.")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds between queries (avoids 429).")
    args = parser.parse_args()

    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    asyncio.run(
        evaluate_e2e(
            dataset_path=Path(args.dataset),
            modes=mode_list,
            checkpoint_path=Path(args.checkpoint),
            out_dir=Path(args.out_dir),
            limit=args.limit,
            delay_sec=args.delay,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
