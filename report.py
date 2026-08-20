"""Percentile benchmark reporter for raw loadtest results.

Reads a ``results/raw_<ts>.json`` file produced by ``loadtest.py`` and emits
a Markdown report (stdout + ``results/report_<ts>.md``) with request counts,
error rate, throughput, and p50/p95/p99 for TTFT, inter-token latency, and
end-to-end latency. Percentiles -- never just the mean -- because latency is
long-tailed and the tail is what users actually feel.

Usage::

    python report.py                        # newest results/raw_*.json
    python report.py results/raw_x.json     # a specific run
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np


def _pcts(values: list[float]) -> dict[str, float] | None:
    """p50/p95/p99 plus mean (context only) for a sample, or None if empty."""
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(arr.mean()),
    }


def _row(label: str, stats: dict[str, float] | None) -> str:
    """One Markdown table row, values in milliseconds."""
    if stats is None:
        return f"| {label} | n/a | n/a | n/a | n/a |"
    cells = " | ".join(f"{stats[k] * 1000.0:.2f}" for k in ("p50", "p95", "p99", "mean"))
    return f"| {label} | {cells} |"


def _latest_raw(out_dir: str) -> str:
    """Newest ``raw_*.json`` in ``out_dir`` (exits with an error if none exist)."""
    candidates = sorted(glob.glob(os.path.join(out_dir, "raw_*.json")), key=os.path.getmtime)
    if not candidates:
        sys.exit(f"[report] no raw_*.json found in {out_dir!r}; run loadtest.py first")
    return candidates[-1]


def build_report(raw_path: str) -> str:
    """Render the Markdown report for one raw results file."""
    with open(raw_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    meta, records = data["meta"], data["records"]

    ok = [r for r in records if r.get("ok")]
    n_total, n_ok = len(records), len(ok)
    n_err = n_total - n_ok
    err_rate = 100.0 * n_err / n_total if n_total else 0.0
    wall_s = float(meta.get("wall_s") or 0.0)
    tokens = sum(int(r.get("tokens") or 0) for r in ok)
    req_s = n_ok / wall_s if wall_s > 0 else 0.0
    tok_s = tokens / wall_s if wall_s > 0 else 0.0

    ttft = _pcts([r["ttft_s"] for r in ok if r.get("ttft_s") is not None])
    itl_pool: list[float] = []
    for r in ok:
        itl_pool.extend(r.get("itl_s") or [])
    itl = _pcts(itl_pool)
    e2e = _pcts([r["e2e_s"] for r in ok if r.get("e2e_s") is not None])

    repro = (
        f"python loadtest.py --url {meta['url']} --concurrency {meta['concurrency']} "
        f"--requests {meta['requests']} --prompt-tokens {meta['prompt_tokens']} "
        f"--max-tokens {meta['max_tokens']}" + (" --stream" if meta.get("stream") else "")
    )
    eng = meta.get("engine")
    if eng:
        server_cmd = (
            f"ENGINE_SLOTS={eng['slots']} PREFILL_MS_PER_TOKEN={eng['prefill_ms_per_token']} "
            f"DECODE_MS_PER_TOKEN={eng['decode_ms_per_token']} MAX_TOKENS_CAP={eng['max_tokens_cap']} "
            "uvicorn server:app --host 0.0.0.0 --port 8000"
        )
    else:
        server_cmd = "uvicorn server:app --host 0.0.0.0 --port 8000  # engine config not captured"

    lines = [
        "# TTFT Inference Benchmark Report",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Source: `{raw_path}`",
        "",
        "## Run configuration",
        "",
        f"- Target: `{meta['url']}` (model `{meta.get('model', 'mock-llm')}`)",
        f"- Concurrency: **{meta['concurrency']}**, total requests: **{meta['requests']}**",
        f"- Prompt tokens: {meta['prompt_tokens']}, max tokens: {meta['max_tokens']}, "
        f"streaming: {meta.get('stream', False)}",
        (f"- Server engine config at test time: `{eng}`" if eng
         else "- Server engine config: not captured"),
        "",
        "## Results",
        "",
        f"- Requests: {n_total} sent, {n_ok} ok, {n_err} failed (error rate {err_rate:.2f}%)",
        f"- Wall time: {wall_s:.2f} s",
        f"- Throughput: **{req_s:.1f} req/s**, **{tok_s:.0f} tokens/s** (client-observed)",
        "",
        "| Metric (client-side) | p50 (ms) | p95 (ms) | p99 (ms) | mean (ms)* |",
        "|---|---:|---:|---:|---:|",
        _row("TTFT", ttft),
        _row("Inter-token latency", itl),
        _row("End-to-end latency", e2e),
        "",
        "\\* Mean shown for context only. Latency is long-tailed: report "
        "p50/p95/p99, never just the mean.",
    ]
    if ttft is None:
        lines += [
            "",
            "TTFT / inter-token rows are n/a: run loadtest with `--stream` so the "
            "client can observe first-token timing over SSE.",
        ]
    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "# server (terminal 1)",
        server_cmd,
        "# load test (terminal 2)",
        repro,
        "# this report",
        f"python report.py {raw_path}",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Render a percentile report from loadtest raw output.")
    ap.add_argument("raw", nargs="?", default=None,
                    help="Path to raw_<ts>.json (default: newest in --out-dir).")
    ap.add_argument("--out-dir", default="results",
                    help="Where raw files live and where the report is written.")
    args = ap.parse_args()

    raw_path = args.raw or _latest_raw(args.out_dir)
    text = build_report(raw_path)
    report_path = os.path.join(
        os.path.dirname(raw_path) or ".", f"report_{time.strftime('%Y%m%d-%H%M%S')}.md"
    )
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"[report] written to {report_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
