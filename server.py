"""OpenAI-compatible mock LLM inference server with Prometheus instrumentation.

Endpoints
---------
* ``POST /v1/completions`` -- OpenAI-style text completion; set
  ``"stream": true`` for token-by-token server-sent events (SSE),
  terminated by ``data: [DONE]``.
* ``GET /metrics`` -- Prometheus exposition (instruments in ``metrics.py``).
* ``GET /healthz`` -- liveness probe plus the effective engine configuration.

The :class:`MockEngine` reproduces the *shape* of real LLM serving latency
without a GPU:

* a prefill delay proportional to prompt tokens (compute-bound phase),
* a fixed per-token decode delay (memory-bandwidth-bound phase),
* a bounded pool of batch slots guarded by a semaphore (serving capacity),
* an admission queue in front of the slots, so queue depth under overload is
  a real, observable quantity rather than a synthetic number.

Configuration via environment variables (read once at startup):

====================== =========================================== =======
Variable               Meaning                                     Default
====================== =========================================== =======
ENGINE_SLOTS           concurrent batch slots                      64
PREFILL_MS_PER_TOKEN   prefill milliseconds per prompt token       0.2
DECODE_MS_PER_TOKEN    decode milliseconds per generated token     15.0
MAX_TOKENS_CAP         hard cap on per-request ``max_tokens``      512
====================== =========================================== =======

Run with exactly ONE worker process -- the semaphore and metrics registry
model a single serving replica::

    uvicorn server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

import metrics as m

_VOCAB: tuple[str, ...] = (
    "the", "mock", "engine", "streams", "plausible", "tokens",
    "so", "you", "can", "benchmark", "latency", "honestly",
)


def _env_int(name: str, default: int) -> int:
    """Read an integer setting from the environment."""
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    """Read a float setting from the environment."""
    return float(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class EngineConfig:
    """Immutable snapshot of the mock engine's tunable knobs."""

    slots: int
    prefill_ms_per_token: float
    decode_ms_per_token: float
    max_tokens_cap: int

    @staticmethod
    def from_env() -> "EngineConfig":
        """Build a config from the ``ENGINE_SLOTS`` / ``*_MS_PER_TOKEN`` env vars."""
        return EngineConfig(
            slots=_env_int("ENGINE_SLOTS", 64),
            prefill_ms_per_token=_env_float("PREFILL_MS_PER_TOKEN", 0.2),
            decode_ms_per_token=_env_float("DECODE_MS_PER_TOKEN", 15.0),
            max_tokens_cap=_env_int("MAX_TOKENS_CAP", 512),
        )


class MockEngine:
    """Simulates continuous-batching inference dynamics without a GPU.

    A request first waits in the admission queue for one of ``slots`` batch
    slots (the queue-depth gauge counts these waiters). Once admitted it pays
    a prefill delay proportional to prompt length, then emits tokens with a
    fixed decode delay each, holding its slot for the whole generation --
    the same lifecycle a sequence has inside a continuous-batching engine.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._slots = asyncio.Semaphore(config.slots)

    async def generate(self, prompt_tokens: int, max_tokens: int) -> AsyncIterator[str]:
        """Yield ``max_tokens`` mock tokens; blocks in the queue when saturated.

        This async-iterator signature is the swap point for a real engine
        (vLLM / SGLang): replace the sleeps with real scheduling and yield
        real detokenized deltas -- callers and metrics stay unchanged.
        """
        m.QUEUE_DEPTH.inc()
        try:
            await self._slots.acquire()
        finally:
            m.QUEUE_DEPTH.dec()
        m.IN_FLIGHT.inc()
        try:
            await asyncio.sleep(prompt_tokens * self.config.prefill_ms_per_token / 1000.0)
            for i in range(max_tokens):
                await asyncio.sleep(self.config.decode_ms_per_token / 1000.0)
                yield _VOCAB[i % len(_VOCAB)] + " "
        finally:
            m.IN_FLIGHT.dec()
            self._slots.release()


class CompletionRequest(BaseModel):
    """The subset of the OpenAI completions request schema the mock honours."""

    model: str = "mock-llm"
    prompt: str | list[str] = ""
    max_tokens: int = Field(default=16, ge=1)
    stream: bool = False
    temperature: float | None = None  # accepted for client compatibility; ignored


ENGINE = MockEngine(EngineConfig.from_env())
app = FastAPI(title="ttft-inference-benchmark", version="1.0.0")


def _prompt_token_count(prompt: str | list[str]) -> int:
    """Whitespace token count (>= 1) -- a stand-in for a real tokenizer."""
    text = " ".join(prompt) if isinstance(prompt, list) else prompt
    return max(1, len(text.split()))


def _chunk(req_id: str, created: int, model: str, text: str, finish: str | None) -> dict:
    """One OpenAI-style completion payload (used for chunks and full bodies)."""
    return {
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "text": text, "logprobs": None, "finish_reason": finish}
        ],
    }


async def _sse_stream(
    req_id: str, created: int, model: str, n_prompt: int, n_out: int, t_start: float
) -> AsyncIterator[str]:
    """Stream SSE events, recording TTFT / inter-token / e2e server-side."""
    status = "cancelled"  # overwritten unless the client disconnects mid-stream
    produced = 0
    t_prev: float | None = None
    try:
        async for token in ENGINE.generate(n_prompt, n_out):
            now = time.perf_counter()
            if t_prev is None:
                m.TTFT_SECONDS.observe(now - t_start)
            else:
                m.ITL_SECONDS.observe(now - t_prev)
            t_prev = now
            produced += 1
            yield f"data: {json.dumps(_chunk(req_id, created, model, token, None))}\n\n"
        final = _chunk(req_id, created, model, "", "length")
        final["usage"] = {
            "prompt_tokens": n_prompt,
            "completion_tokens": produced,
            "total_tokens": n_prompt + produced,
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"
        status = "success"
    except Exception:
        status = "error"
        raise
    finally:
        m.E2E_SECONDS.observe(time.perf_counter() - t_start)
        m.GENERATED_TOKENS.inc(produced)
        m.REQUESTS.labels(status=status).inc()


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    """OpenAI-style completion endpoint (streaming and non-streaming)."""
    t_start = time.perf_counter()
    req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    n_prompt = _prompt_token_count(req.prompt)
    n_out = min(req.max_tokens, ENGINE.config.max_tokens_cap)

    if req.stream:
        return StreamingResponse(
            _sse_stream(req_id, created, req.model, n_prompt, n_out, t_start),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    parts: list[str] = []
    t_prev: float | None = None
    try:
        async for token in ENGINE.generate(n_prompt, n_out):
            now = time.perf_counter()
            if t_prev is None:
                m.TTFT_SECONDS.observe(now - t_start)
            else:
                m.ITL_SECONDS.observe(now - t_prev)
            t_prev = now
            parts.append(token)
    except Exception:
        m.REQUESTS.labels(status="error").inc()
        raise
    m.E2E_SECONDS.observe(time.perf_counter() - t_start)
    m.GENERATED_TOKENS.inc(len(parts))
    m.REQUESTS.labels(status="success").inc()
    body = _chunk(req_id, created, req.model, "".join(parts), "length")
    body["usage"] = {
        "prompt_tokens": n_prompt,
        "completion_tokens": len(parts),
        "total_tokens": n_prompt + len(parts),
    }
    return body


@app.get("/metrics")
async def metrics_endpoint() -> Response:
    """Prometheus exposition endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/healthz")
async def healthz() -> dict:
    """Liveness probe; echoes the engine config so reports are reproducible."""
    return {"status": "ok", "engine": asdict(ENGINE.config)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        log_level="info",
    )
