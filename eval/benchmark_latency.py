"""Async latency & laptop RAM benchmark against FastAPI SSE (/api/v1/chat/stream)."""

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

import httpx
import psutil

SAMPLE_QUERIES = [
    "Which model reports the highest PopQA score in our database?",
    "How many papers are in each topic cluster in papers.db?",
    "What three confidence actions does CRAG's retrieval evaluator trigger?",
    "How does Direct Preference Optimization eliminate the explicit reward model?",
    "What was the exact closing stock price of NVIDIA on November 1, 2026?",
    "What three memory-saving innovations does QLoRA introduce?",
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 1)


def measure_app_ram_mb() -> float:
    """Sum RSS memory (MB) across local Python processes belonging to MCP, FastAPI, and Chainlit."""
    total_bytes = 0
    keywords = ("src.mcp_server.server", "src.api.main", "chainlit", "start_local.py")
    for proc in psutil.process_iter(["cmdline", "memory_info"]):
        try:
            cmdline = " ".join(proc.info.get("cmdline") or [])
            if any(kw in cmdline for kw in keywords):
                mem = proc.info.get("memory_info")
                if mem is not None:
                    total_bytes += mem.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total_bytes / (1024 * 1024), 1)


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


async def _run_one_request(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    query: str,
) -> dict[str, Any]:
    async with sem:
        thread_id = f"bench_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        ttfe_ms: float | None = None
        ttft_ms: float | None = None
        status_code = 0
        error: str | None = None

        try:
            async with client.stream(
                "POST",
                f"{base_url}/api/v1/chat/stream",
                json={"thread_id": thread_id, "query": query},
            ) as resp:
                status_code = resp.status_code
                if resp.status_code != 200:
                    error = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                else:
                    current_event = "message"
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip("\r\n")
                        if line.startswith("event:"):
                            current_event = line.split(":", 1)[1].strip()
                            now_ms = (time.perf_counter() - t0) * 1000.0
                            if ttfe_ms is None:
                                ttfe_ms = round(now_ms, 1)
                            if current_event == "token" and ttft_ms is None:
                                ttft_ms = round(now_ms, 1)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)

        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "query": query[:60],
            "status_code": status_code,
            "ok": status_code == 200 and error is None,
            "ttfe_ms": ttfe_ms if ttfe_ms is not None else e2e_ms,
            "ttft_ms": ttft_ms if ttft_ms is not None else e2e_ms,
            "e2e_ms": e2e_ms,
            "ram_mb": measure_app_ram_mb(),
            "error": error,
        }


async def run_benchmark(
    *,
    base_url: str,
    num_requests: int,
    concurrency: int,
    out_dir: Path,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    queries = [SAMPLE_QUERIES[i % len(SAMPLE_QUERIES)] for i in range(num_requests)]

    print(
        f"[BENCHMARK] target={base_url} | requests={num_requests} | concurrency={concurrency}",
        flush=True,
    )
    async with httpx.AsyncClient(timeout=120.0) as client:
        # Verify server is reachable first
        health = await client.get(f"{base_url}/health")
        print(f"[HEALTH] status={health.status_code} | body={health.text[:160]}", flush=True)

        results = await asyncio.gather(
            *[_run_one_request(client, sem, base_url, q) for q in queries]
        )

    ok_runs = [r for r in results if r["ok"]]
    ttfe_vals = [r["ttfe_ms"] for r in ok_runs]
    ttft_vals = [r["ttft_ms"] for r in ok_runs]
    e2e_vals = [r["e2e_ms"] for r in ok_runs]
    ram_vals = [r["ram_mb"] for r in results if r["ram_mb"] > 0]

    summary = {
        "git_commit": _git_short_sha(),
        "base_url": base_url,
        "num_requests": num_requests,
        "concurrency": concurrency,
        "success_count": len(ok_runs),
        "success_rate": round(len(ok_runs) / max(1, num_requests), 4),
        "ttfe_p50_ms": percentile(ttfe_vals, 50),
        "ttfe_p95_ms": percentile(ttfe_vals, 95),
        "ttft_p50_ms": percentile(ttft_vals, 50),
        "ttft_p95_ms": percentile(ttft_vals, 95),
        "e2e_p50_ms": percentile(e2e_vals, 50),
        "e2e_p95_ms": percentile(e2e_vals, 95),
        "peak_ram_mb": max(ram_vals) if ram_vals else measure_app_ram_mb(),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    sha = summary["git_commit"]
    json_path = out_dir / f"latency_benchmark_{sha}.json"
    md_path = out_dir / f"latency_benchmark_{sha}.md"

    json_path.write_text(
        json.dumps({"summary": summary, "runs": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_table = (
        f"# Laptop Latency & RAM Benchmark (commit `{sha}`)\n\n"
        "| Metric | Value | Target |\n"
        "| :--- | :---: | :---: |\n"
        f"| Success Rate (`n={num_requests}`, `c={concurrency}`) | {summary['success_rate']:.1%} | >= 95% |\n"
        f"| TTFE p50 / p95 | {summary['ttfe_p50_ms']} ms / {summary['ttfe_p95_ms']} ms | < 400 ms |\n"
        f"| TTFT p50 / p95 | {summary['ttft_p50_ms']} ms / {summary['ttft_p95_ms']} ms | p50 < 3500 ms |\n"
        f"| E2E Latency p50 / p95 | {summary['e2e_p50_ms']} ms / {summary['e2e_p95_ms']} ms | - |\n"
        f"| Peak Laptop RAM (MCP + FastAPI + Chainlit) | {summary['peak_ram_mb']} MB | < 1500 MB |\n"
    )
    md_path.write_text(md_table, encoding="utf-8")

    print(f"\n{md_table}")
    print(f"[SAVED] {json_path}\n[SAVED] {md_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI SSE latency & laptop RAM.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--num-requests", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--out-dir", default="eval/reports")
    args = parser.parse_args()

    asyncio.run(
        run_benchmark(
            base_url=args.base_url.rstrip("/"),
            num_requests=args.num_requests,
            concurrency=args.concurrency,
            out_dir=Path(args.out_dir),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
