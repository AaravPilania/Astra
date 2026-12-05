"""Optional OpenAI-compatible adapter (paid APIs). Skips cleanly without a key."""

from __future__ import annotations

import os
import time
from typing import Any

from astra.adapters.base import ChatMessage, GenerationResult

# Rough public list prices (USD / 1M tokens) — only used when a key is present.
_PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class OpenAICompatAdapter:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )
        self.name = f"openai:{model}"

    def available(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not set; use a local HF/Ollama adapter instead"
            )
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            kwargs["stop"] = stop

        t0 = time.perf_counter()
        resp = client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = resp.choices[0].message.content or ""
        usage = resp.usage
        pt = int(usage.prompt_tokens) if usage else 0
        ct = int(usage.completion_tokens) if usage else 0
        pin, pout = _PRICES.get(self.model, (0.0, 0.0))
        cost = (pt * pin + ct * pout) / 1_000_000.0
        return GenerationResult(
            text=choice.strip(),
            model=self.name,
            latency_ms=latency_ms,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=cost,
            raw={"backend": "openai_compat", "id": resp.id},
        )
