# ttft-inference-benchmark

An OpenAI-compatible **mock LLM inference service** with first-class Prometheus
instrumentation, a **high-concurrency load-test harness** (1000+ concurrent
requests), and a **percentile benchmark reporter**. Everything runs offline on
a laptop -- no GPU, no API keys -- yet exercises the same serving mechanics
(prefill, decode, batch slots, admission queues) that dominate real LLM
latency.

## Why this exists: measurement before optimization

You cannot tune what you have not measured. Before touching batch sizes,
quantization, or KV-cache tricks, a serving stack needs a trustworthy harness
that answers four questions under load:

| Metric | Question it answers |
|---|---|
| **TTFT** (time to first token) | How long until the user sees *anything*? Dominated by queueing + prefill. |
| **ITL** (inter-token latency) | How smooth is the stream? Dominated by decode step time. |
| **Throughput** (req/s, tokens/s) | How much work does the replica actually complete? |
| **Queue depth** | How far past capacity are we? The leading indicator of TTFT collapse. |

And one rule: **report percentiles (p50/p95/p99), never just the mean.**
Latency is long-tailed; a mean hides exactly the tail your users feel.

This repo is that harness, built as a standalone, reproducible project with a
mock engine standing in for the GPU so the *measurement machinery* can be
developed and verified anywhere.

## Code map

| File | Responsibility |
|---|---|
| [`server.py`](server.py) | FastAPI app: `POST /v1/completions` (SSE streaming + non-streaming), `GET /metrics`, `GET /healthz`. Contains `MockEngine`: prefill delay per prompt token, per-token decode delay, batch-slot semaphore, admission queue. |
| [`metrics.py`](metrics.py) | Prometheus instruments: TTFT / inter-token / e2e histograms, token + request counters, queue-depth and in-flight gauges, with documented bucket choices. |
| [`loadtest.py`](loadtest.py) | asyncio + httpx load generator. Measures **client-side** TTFT, inter-token gaps, and e2e latency per request; writes `results/raw_<ts>.json`. |
| [`report.py`](report.py) | Turns a raw results file into `results/report_<ts>.md`: request count, error rate, throughput, p50/p95/p99 tables, and exact reproduction commands. |
| [`dashboards/grafana.json`](dashboards/grafana.json) | Grafana dashboard: TTFT p95, ITL p95, tokens/s, queue depth, in-flight requests. |
| [`prometheus.yml`](prometheus.yml) | Prometheus scrape config for the service (localhost:8000, 5 s interval). |
| [`requirements.txt`](requirements.txt) | Dependencies (fastapi, uvicorn, httpx, prometheus-client, numpy). |
| [`.gitignore`](.gitignore) | Keeps caches, virtualenvs, and generated `results/` out of git. |

## Architecture

```mermaid
flowchart LR
    LT["loadtest.py<br/>async workers, client-side TTFT / ITL / e2e"] -->|"HTTP POST /v1/completions"| API["server.py<br/>FastAPI endpoint"]

    subgraph service["mock inference service (one process = one replica)"]
        API --> Q["admission queue<br/>(waiters beyond slot capacity)"]
        Q --> SLOTS["batch slots<br/>(semaphore, ENGINE_SLOTS)"]
        SLOTS --> ENG["MockEngine<br/>prefill delay + per-token decode delay"]
        ENG -->|"SSE token stream"| API
        API -->|"observe"| MET["metrics.py<br/>histograms, counters, gauges"]
    end

    MET -->|"GET /metrics"| PROM["Prometheus<br/>(prometheus.yml, 5s scrape)"]
    PROM --> GRAF["Grafana<br/>(dashboards/grafana.json)"]
    LT --> RAW["results/raw_&lt;ts&gt;.json"]
    RAW --> REP["report.py<br/>p50 / p95 / p99 report"]
```

## Quickstart

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start the server (one worker = one replica)

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Tunables (environment variables, read at startup):

| Variable | Default | Meaning |
|---|---:|---|
| `ENGINE_SLOTS` | 64 | Concurrent batch slots; requests beyond this wait in the admission queue. |
| `PREFILL_MS_PER_TOKEN` | 0.2 | Prefill cost per prompt token (compute-bound flavor). |
| `DECODE_MS_PER_TOKEN` | 15.0 | Decode cost per generated token (memory-bound flavor). |
| `MAX_TOKENS_CAP` | 512 | Hard cap on `max_tokens` per request. |

Smoke test:

```bash
curl -s http://localhost:8000/healthz
curl -N -s http://localhost:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "hello there", "max_tokens": 8, "stream": true}'
```

### 3. Load test

Small shakeout run:

```bash
python loadtest.py --concurrency 100 --requests 300 --prompt-tokens 64 --max-tokens 32 --stream
```

The headline run -- past 1000 concurrent requests (raise your file-descriptor
limit first, e.g. `ulimit -n 65535`, for both server and client shells):

```bash
python loadtest.py --concurrency 1000 --requests 5000 --prompt-tokens 128 --max-tokens 32 --stream
```

Each run writes `results/raw_<ts>.json` with one record per request
(client-side TTFT, all inter-token gaps, e2e latency, token count, error).

### 4. Report

```bash
python report.py                              # newest raw file
python report.py results/raw_20250101-120000.json
```

Prints and writes `results/report_<ts>.md`: request count, error rate, req/s
and tokens/s, and p50/p95/p99 for TTFT / ITL / e2e -- plus the exact commands
to reproduce the run.

### 5. Optional: Prometheus + Grafana

```bash
prometheus --config.file=prometheus.yml
```

Then import `dashboards/grafana.json` into Grafana and point its data-source
variable at your Prometheus. You get live panels for TTFT p95, ITL p95,
tokens/s, queue depth, and in-flight requests -- watch queue depth spike the
moment offered concurrency exceeds `ENGINE_SLOTS`.

## Swapping in a real engine

`MockEngine.generate(prompt_tokens, max_tokens) -> AsyncIterator[str]` is the
single seam between the measurement machinery and the "GPU". It mirrors the
async token-iterator surface a vLLM-backed engine (`AsyncLLMEngine.generate`)
or an SGLang backend exposes: admission, prefill, then an async stream of
decoded token deltas. To benchmark a real engine:

1. Implement the same async-iterator method on top of the engine's streaming
   API. The engine's own scheduler replaces the semaphore; keep the
   queue-depth gauge wired to its pending-request count.
2. Leave `server.py`'s SSE plumbing, `metrics.py`, `loadtest.py`, and
   `report.py` untouched -- they depend only on the iterator and the HTTP
   contract.

The numbers become real; the methodology, dashboards, and reports stay
identical -- which is the point of building the harness first.

## Curriculum

This project is the end artifact of the open roadmap at
[patchy631/time-to-first-token](https://github.com/patchy631/time-to-first-token):
deploy an inference service, instrument it, load test past 1000 concurrent
requests, tune, and publish the results as a reproducible benchmark. All code
here is an original, self-contained implementation of that goal.
