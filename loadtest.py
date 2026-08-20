"""Asyncio + httpx load generator for the mock inference service.

Sends ``--requests`` total completions through ``--concurrency`` persistent
workers sharing one ``AsyncClient`` (connection pool sized to the
concurrency). For streaming runs it parses the SSE stream and measures
CLIENT-side:

* **TTFT** -- time from sending the request to the first token event,
* **inter-token gaps** -- spacing between consecutive token events,
* **end-to-end latency** -- send to stream close (or full body if not
  streaming; TTFT/ITL are only observable with ``--stream``).

Raw per-request records are written to ``results/raw_<timestamp>.json`` for
``report.py`` to turn into a percentile report.

Examples::

    python loadtest.py --concurrency 100 --requests 300 --prompt-tokens 64 --max-tokens 32 --stream
    python loadtest.py --concurrency 1000 --requests 5000 --prompt-tokens 128 --max-tokens 32 --stream
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import httpx


def build_parser() -> argparse.ArgumentParser:
    """CLI definition."""
    p = argparse.ArgumentParser(
        description="High-concurrency load generator measuring client-side TTFT/ITL/e2e."
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of the inference service.")
    p.add_argument("--concurrency", type=int, default=200, help="Concurrent in-flight requests (1000+ supported).")
    p.add_argument("--requests", type=int, default=1000, help="Total number of requests to send.")
    p.add_argument("--prompt-tokens", type=int, default=128, help="Whitespace tokens in the synthetic prompt.")
    p.add_argument("--max-tokens", type=int, default=64, help="Tokens to request per completion.")
    p.add_argument("--stream", action="store_true", help="Use SSE streaming (required for client-side TTFT/ITL).")
    p.add_argument("--model", default="mock-llm", help="Model name to send.")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    p.add_argument("--out-dir", default="results", help="Directory for raw_<ts>.json output.")
    return p


async def _stream_request(
    client: httpx.AsyncClient, url: str, payload: dict, t_send: float, rec: dict
) -> None:
    """Consume one SSE stream, filling ``ttft_s`` / ``itl_s`` / ``tokens`` on ``rec``."""
    async with client.stream("POST", url, json=payload) as resp:
        rec["status"] = resp.status_code
        if resp.status_code != 200:
            rec["error"] = (await resp.aread())[:200].decode("utf-8", "replace")
            return
        t_prev: float | None = None
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            now = time.perf_counter()
            text = json.loads(data)["choices"][0]["text"]
            if not text:
                continue  # the final finish_reason chunk carries no token
            if t_prev is None:
                rec["ttft_s"] = now - t_send
            else:
                rec["itl_s"].append(now - t_prev)
            t_prev = now
            rec["tokens"] += 1
        rec["ok"] = True


async def _plain_request(
    client: httpx.AsyncClient, url: str, payload: dict, t_send: float, rec: dict
) -> None:
    """One non-streaming request; only e2e latency and token count are observable."""
    resp = await client.post(url, json=payload)
    rec["status"] = resp.status_code
    if resp.status_code != 200:
        rec["error"] = resp.text[:200]
        return
    usage = resp.json().get("usage", {})
    rec["tokens"] = int(usage.get("completion_tokens", 0))
    rec["ok"] = True


async def _one_request(
    client: httpx.AsyncClient, base_url: str, payload: dict, stream: bool
) -> dict:
    """Issue a single request and return its raw measurement record."""
    rec: dict = {
        "ok": False, "status": None, "ttft_s": None, "itl_s": [],
        "tokens": 0, "e2e_s": None, "error": None,
    }
    url = base_url.rstrip("/") + "/v1/completions"
    t_send = time.perf_counter()
    try:
        if stream:
            await _stream_request(client, url, payload, t_send, rec)
        else:
            await _plain_request(client, url, payload, t_send, rec)
    except Exception as exc:  # timeouts, resets, protocol errors -> recorded, not raised
        rec["ok"] = False
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["e2e_s"] = time.perf_counter() - t_send
    return rec


async def _worker(
    client: httpx.AsyncClient,
    payload: dict,
    base_url: str,
    stream: bool,
    jobs: "asyncio.Queue[int]",
    records: list[dict],
    progress: dict,
    total: int,
) -> None:
    """Pull request indices off the job queue until it is empty."""
    while True:
        try:
            idx = jobs.get_nowait()
        except asyncio.QueueEmpty:
            return
        rec = await _one_request(client, base_url, payload, stream)
        rec["index"] = idx
        records.append(rec)
        progress["done"] += 1
        if progress["done"] % progress["step"] == 0 or progress["done"] == total:
            print(f"[loadtest] {progress['done']}/{total} done", flush=True)


async def _fetch_engine_config(client: httpx.AsyncClient, base_url: str) -> dict | None:
    """Grab the server's engine config from /healthz for the report metadata."""
    try:
        resp = await client.get(base_url.rstrip("/") + "/healthz")
        return resp.json().get("engine") if resp.status_code == 200 else None
    except Exception:
        return None


async def run(args: argparse.Namespace) -> int:
    """Execute the load test; returns a process exit code."""
    total = args.requests
    prompt = " ".join(f"tok{i % 97}" for i in range(args.prompt_tokens))
    payload = {
        "model": args.model, "prompt": prompt,
        "max_tokens": args.max_tokens, "stream": args.stream,
    }
    limits = httpx.Limits(
        max_connections=args.concurrency + 32,
        max_keepalive_connections=args.concurrency,
    )
    records: list[dict] = []
    progress = {"done": 0, "step": max(1, total // 10)}
    jobs: asyncio.Queue[int] = asyncio.Queue()
    for i in range(total):
        jobs.put_nowait(i)

    # trust_env=False: never route benchmark traffic through HTTP(S)/SOCKS
    # proxies picked up from the environment -- it would corrupt every number.
    async with httpx.AsyncClient(
        limits=limits, timeout=httpx.Timeout(args.timeout), trust_env=False
    ) as client:
        engine_cfg = await _fetch_engine_config(client, args.url)
        started_unix = time.time()
        t0 = time.perf_counter()
        workers = [
            asyncio.create_task(
                _worker(client, payload, args.url, args.stream, jobs, records, progress, total)
            )
            for _ in range(min(args.concurrency, total))
        ]
        await asyncio.gather(*workers)
        wall_s = time.perf_counter() - t0

    n_ok = sum(1 for r in records if r["ok"])
    tokens = sum(r["tokens"] for r in records)
    meta = {
        "url": args.url, "concurrency": args.concurrency, "requests": total,
        "prompt_tokens": args.prompt_tokens, "max_tokens": args.max_tokens,
        "stream": args.stream, "model": args.model, "timeout_s": args.timeout,
        "started_unix": started_unix, "wall_s": wall_s, "engine": engine_cfg,
        "client": "httpx + asyncio worker pool",
    }
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"raw_{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "records": records}, fh)

    print(
        f"[loadtest] {n_ok}/{total} ok, {total - n_ok} failed, wall {wall_s:.2f}s, "
        f"{n_ok / wall_s:.1f} req/s, {tokens / wall_s:.0f} tokens/s (client-observed)"
    )
    print(f"[loadtest] raw records -> {path}")
    print(f"[loadtest] next: python report.py {path}")
    return 0 if n_ok else 1


def main() -> None:
    """CLI entry point."""
    sys.exit(asyncio.run(run(build_parser().parse_args())))


if __name__ == "__main__":
    main()
