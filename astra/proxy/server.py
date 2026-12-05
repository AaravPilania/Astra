"""OpenAI-compatible proxy server."""

import time
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from astra.models import InferenceProvider
from astra.sdk.client import AstraClient

app = FastAPI(title="Astra Proxy")

proxy_config: Dict[str, Any] = {}


def init_proxy(
    project_id: str,
    astra_api_url: str,
    upstream_url: str,
    upstream_api_key: Optional[str] = None,
):
    """Initialize the proxy configuration."""
    global proxy_config
    proxy_config = {
        "project_id": project_id,
        "astra_client": AstraClient(project_id=project_id, api_url=astra_api_url),
        "upstream_url": upstream_url.rstrip("/"),
        "upstream_api_key": upstream_api_key,
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    """Proxy OpenAI chat completions endpoint."""
    if not proxy_config:
        raise HTTPException(status_code=500, detail="Proxy not initialized")

    body = await request.json()
    headers = dict(request.headers)

    if proxy_config["upstream_api_key"]:
        headers["Authorization"] = f"Bearer {proxy_config['upstream_api_key']}"

    model = body.get("model", "unknown")
    messages = body.get("messages", [])
    prompt = messages[-1].get("content", "") if messages else ""

    start_time = time.perf_counter()

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(
                f"{proxy_config['upstream_url']}/v1/chat/completions",
                json=body,
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Upstream error: {str(e)}")

    latency_ms = (time.perf_counter() - start_time) * 1000

    response_data = response.json()
    response_text = ""
    if "choices" in response_data and len(response_data["choices"]) > 0:
        response_text = response_data["choices"][0].get("message", {}).get("content", "")

    usage = response_data.get("usage", {})
    tokens_prompt = usage.get("prompt_tokens")
    tokens_completion = usage.get("completion_tokens")

    astra_client: AstraClient = proxy_config["astra_client"]
    astra_client.capture(
        provider=InferenceProvider.OPENAI,
        model=model,
        prompt=prompt,
        response=response_text,
        latency_ms=latency_ms,
        tokens_prompt=tokens_prompt,
        tokens_completion=tokens_completion,
    )

    return JSONResponse(content=response_data, status_code=response.status_code)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}
