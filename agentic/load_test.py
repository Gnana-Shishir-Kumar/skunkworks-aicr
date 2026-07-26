#!/usr/bin/env python3
"""Concurrent load generator against a vLLM OpenAI-compatible chat endpoint.

Simulates bursty agentic traffic (Track 3): many short-lived requests arriving
in overlapping waves. Uses asyncio + httpx for high concurrency without
blocking threads.

Usage:
  python agentic/load_test.py --num-requests 50 --concurrency 10 --prompt-length 256
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_URL = os.environ.get(
    "VLLM_CHAT_URL",
    "http://localhost:8000/v1/chat/completions",
)
DEFAULT_MODEL = os.environ.get("MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
DEFAULT_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")


@dataclass
class RequestResult:
    """Per-request timing and token accounting."""

    ok: bool
    latency_s: float
    completion_tokens: int
    error: str | None = None


def _build_prompt(prompt_length: int) -> str:
    """Build a roughly ``prompt_length``-token prompt via word repetition.

    Tokenization is model-specific; we approximate 1 token ≈ 1 word for load
    shaping. Good enough for relative stress tests across concurrency levels.
    """
    # Deterministic filler so runs are comparable.
    word = "benchmark"
    words = [word] * max(prompt_length, 1)
    return (
        "Please paraphrase the following text briefly.\n\n" + " ".join(words)
    )


async def _one_request(
    client: httpx.AsyncClient,
    *,
    url: str,
    model: str,
    prompt: str,
    semaphore: asyncio.Semaphore,
) -> RequestResult:
    """Fire a single chat completion; respect the concurrency semaphore."""
    headers = {
        "Authorization": f"Bearer {DEFAULT_API_KEY}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
    }

    async with semaphore:
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, json=payload, headers=headers)
            latency = time.perf_counter() - t0
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            completion_tokens = int(usage.get("completion_tokens") or 0)
            return RequestResult(
                ok=True,
                latency_s=latency,
                completion_tokens=completion_tokens,
            )
        except Exception as exc:  # noqa: BLE001 — summarize failures in report
            latency = time.perf_counter() - t0
            return RequestResult(
                ok=False,
                latency_s=latency,
                completion_tokens=0,
                error=str(exc),
            )


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Nearest-rank percentile for a pre-sorted list (p in 0..100)."""
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


async def run_load_test(
    *,
    num_requests: int,
    concurrency: int,
    prompt_length: int,
    url: str,
    model: str,
    timeout_s: float = 120.0,
) -> None:
    """Launch ``num_requests`` chat calls with at most ``concurrency`` in flight."""
    prompt = _build_prompt(prompt_length)
    semaphore = asyncio.Semaphore(concurrency)

    print(
        f"load_test: url={url} model={model} "
        f"n={num_requests} concurrency={concurrency} prompt_length≈{prompt_length}"
    )

    limits = httpx.Limits(
        max_connections=max(concurrency, 10),
        max_keepalive_connections=max(concurrency, 10),
    )
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        wall_t0 = time.perf_counter()
        tasks = [
            _one_request(
                client,
                url=url,
                model=model,
                prompt=prompt,
                semaphore=semaphore,
            )
            for _ in range(num_requests)
        ]
        results = await asyncio.gather(*tasks)
        wall_elapsed = time.perf_counter() - wall_t0

    ok_results = [r for r in results if r.ok]
    err_results = [r for r in results if not r.ok]
    latencies = sorted(r.latency_s for r in ok_results)
    total_tokens = sum(r.completion_tokens for r in ok_results)

    avg_latency = statistics.mean(latencies) if latencies else float("nan")
    p95_latency = _percentile(latencies, 95.0)
    tokens_per_sec = total_tokens / wall_elapsed if wall_elapsed > 0 else 0.0

    print("---------- summary ----------")
    print(f"  requests total : {num_requests}")
    print(f"  succeeded      : {len(ok_results)}")
    print(f"  failed         : {len(err_results)}")
    print(f"  wall time (s)  : {wall_elapsed:.3f}")
    print(f"  avg latency (s): {avg_latency:.3f}")
    print(f"  p95 latency (s): {p95_latency:.3f}")
    print(f"  tokens/sec     : {tokens_per_sec:.2f}")
    if err_results:
        print("  sample errors  :")
        for r in err_results[:5]:
            print(f"    - {r.error}")


def main() -> int:
    """Parse CLI args and run the async load test."""
    parser = argparse.ArgumentParser(
        description="Concurrent httpx load test against a vLLM chat endpoint.",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=20,
        help="Total number of chat completion requests (default: 20)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Max in-flight requests (default: 5)",
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        default=128,
        help="Approximate prompt length in words/tokens (default: 128)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_URL,
        help=f"Chat completions URL (default: {DEFAULT_URL})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model name (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    if args.num_requests < 1:
        raise SystemExit("--num-requests must be >= 1")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    if args.prompt_length < 1:
        raise SystemExit("--prompt-length must be >= 1")

    asyncio.run(
        run_load_test(
            num_requests=args.num_requests,
            concurrency=args.concurrency,
            prompt_length=args.prompt_length,
            url=args.url,
            model=args.model,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
