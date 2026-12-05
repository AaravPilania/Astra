"""OpenAI-compatible proxy that captures every chat completion."""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from astra.adapters.base import ChatMessage
from astra.adapters.factory import default_local_spec, resolve_adapter
from astra.sdk.client import AstraClient, CaptureEvent

app = FastAPI(title="Astra OpenAI-compatible proxy", version="0.1.0")

_client = AstraClient(model=default_local_spec(), app_name="proxy")
_captures: list[CaptureEvent] = []


def configure(model: str | None = None, sink_url: str | None = None) -> None:
    global _client
    spec = model or default_local_spec()
    _client = AstraClient(model=spec, sink_url=sink_url, app_name="proxy")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": getattr(_client.adapter, "name", "unknown")}


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    name = getattr(_client.adapter, "name", "astra-local")
    return {
        "object": "list",
        "data": [{"id": name, "object": "model", "owned_by": "astra"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    body = await request.json()
    messages = body.get("messages") or []
    if not messages:
        raise HTTPException(400, "messages required")
    temperature = float(body.get("temperature") or 0.0)
    max_tokens = int(body.get("max_tokens") or 256)
    # Optional per-request model override
    model_override = body.get("model")
    client = _client
    if model_override and not str(model_override).startswith("astra"):
        try:
            client = AstraClient(model=str(model_override), app_name="proxy")
        except Exception:
            client = _client

    result = client.complete(
        messages, temperature=temperature, max_tokens=max_tokens
    )
    if client.events:
        _captures.append(client.events[-1])

    created = int(time.time())
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    payload = {
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": result.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        },
        "astra": {
            "latency_ms": result.latency_ms,
            "cost_usd": result.cost_usd,
        },
    }
    return JSONResponse(payload)


@app.get("/v1/astra/captures")
def get_captures(limit: int = 100) -> dict[str, Any]:
    items = _captures[-limit:]
    return {"n": len(items), "captures": [c.to_dict() for c in items]}


@app.delete("/v1/astra/captures")
def clear_captures() -> dict[str, str]:
    _captures.clear()
    _client.clear()
    return {"status": "cleared"}


def create_app(model: str | None = None) -> FastAPI:
    configure(model=model)
    return app
