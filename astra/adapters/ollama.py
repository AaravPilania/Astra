"""Ollama adapter — used when a local Ollama daemon is available."""

from __future__ import annotations

import time
from typing import Any

import httpx

from astra.adapters.base import ChatMessage, GenerationResult


class OllamaAdapter:
    def __init__(
        self,
        model: str = "qwen2.5:0.5b",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.name = f"ollama:{model}"

    def available(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if stop:
            payload["options"]["stop"] = stop

        t0 = time.perf_counter()
        r = httpx.post(
            f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
        )
        r.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = r.json()
        text = (data.get("message") or {}).get("content", "")
        return GenerationResult(
            text=text.strip(),
            model=self.name,
            latency_ms=latency_ms,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            cost_usd=0.0,
            raw={"backend": "ollama"},
        )
