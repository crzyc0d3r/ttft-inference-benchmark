"""Prometheus instruments for the mock inference service.

All instruments live in the default process-wide registry; run the server as
a single process so a scrape sees one coherent replica.

Metric names as scraped from ``GET /metrics``:

* ``llm_ttft_seconds{_bucket,_sum,_count}``          -- histogram
* ``llm_inter_token_latency_seconds{...}``           -- histogram
* ``llm_e2e_latency_seconds{...}``                   -- histogram
* ``llm_generated_tokens_total``                     -- counter
* ``llm_requests_total{status=...}``                 -- counter
* ``llm_queue_depth``                                -- gauge
* ``llm_in_flight_requests``                         -- gauge

Bucket rationale
----------------
Serving latency is long-tailed, so buckets are spaced roughly
logarithmically: that preserves p95/p99 resolution across three orders of
magnitude instead of wasting buckets on a linear grid.

* **TTFT (5 ms .. 60 s)** -- a healthy TTFT sits well under 1 s; the upper
  buckets exist so queueing collapse under overload is *visible* in the
  histogram rather than clipped into a single overflow bucket.
* **Inter-token latency (1 ms .. 1 s)** -- steady-state decode is a few ms to
  a few tens of ms per token; observations at 100 ms+ indicate scheduler
  stalls or event-loop starvation and deserve their own buckets.
* **End-to-end (25 ms .. 120 s)** -- bounded below by prefill + one decode
  step and above by queue wait + full generation; the wide top end keeps
  near-timeout requests measurable.
"""
from prometheus_client import Counter, Gauge, Histogram

TTFT_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
)
ITL_BUCKETS: tuple[float, ...] = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0,
)
E2E_BUCKETS: tuple[float, ...] = (
    0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
)

TTFT_SECONDS = Histogram(
    "llm_ttft_seconds",
    "Server-side time from request arrival to the first generated token, in seconds.",
    buckets=TTFT_BUCKETS,
)

ITL_SECONDS = Histogram(
    "llm_inter_token_latency_seconds",
    "Server-side gap between consecutive generated tokens, in seconds.",
    buckets=ITL_BUCKETS,
)

E2E_SECONDS = Histogram(
    "llm_e2e_latency_seconds",
    "Server-side end-to-end request latency (arrival to last byte), in seconds.",
    buckets=E2E_BUCKETS,
)

GENERATED_TOKENS = Counter(
    "llm_generated_tokens",
    "Total tokens generated across all requests.",
)

REQUESTS = Counter(
    "llm_requests",
    "Completed completion requests, labelled by final status "
    "(success | error | cancelled).",
    ["status"],
)

QUEUE_DEPTH = Gauge(
    "llm_queue_depth",
    "Requests currently waiting in the admission queue for a batch slot.",
)

IN_FLIGHT = Gauge(
    "llm_in_flight_requests",
    "Requests currently holding a batch slot (in prefill or decode).",
)
