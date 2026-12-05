"""Python SDK that captures prompts, responses, latency and cost."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from astra.adapters.base import ChatMessage, GenerationResult, LLMAdapter
from astra.adapters.factory import resolve_adapter


@dataclass
class CaptureEvent:
    id: str
    ts: float
    messages: list[dict[str, str]]
    response: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class AstraClient:
    """
    Drop-in capture wrapper around any LLM adapter.

        client = AstraClient(model="hf:qwen2.5-0.5b")
        text = client.chat([{"role":"user","content":"hi"}])
    """

    def __init__(
        self,
        model: str = "hf:qwen2.5-0.5b",
        *,
        adapter: LLMAdapter | None = None,
        sink_url: str | None = None,
        sink_path: str | Path | None = None,
        app_name: str = "default",
        on_capture: Callable[[CaptureEvent], None] | None = None,
    ) -> None:
        self.adapter = adapter or resolve_adapter(model)
        self.sink_url = sink_url
        self.sink_path = Path(sink_path) if sink_path else None
        self.app_name = app_name
        self.on_capture = on_capture
        self._events: list[CaptureEvent] = []
        self._lock = threading.Lock()

    @property
    def events(self) -> list[CaptureEvent]:
        with self._lock:
            return list(self._events)

    def chat(
        self,
        messages: list[dict[str, str]] | list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        result = self.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
        )
        return result.text

    def complete(
        self,
        messages: list[dict[str, str]] | list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        metadata: dict[str, Any] | None = None,
    ) -> GenerationResult:
        normalized: list[ChatMessage] = []
        for m in messages:
            if isinstance(m, ChatMessage):
                normalized.append(m)
            else:
                normalized.append(ChatMessage(role=m["role"], content=m["content"]))

        result = self.adapter.generate(
            normalized, temperature=temperature, max_tokens=max_tokens
        )
        event = CaptureEvent(
            id=str(uuid.uuid4()),
            ts=time.time(),
            messages=[{"role": m.role, "content": m.content} for m in normalized],
            response=result.text,
            model=result.model,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cost_usd=result.cost_usd,
            metadata={"app": self.app_name, **(metadata or {})},
        )
        with self._lock:
            self._events.append(event)
        self._emit(event)
        if self.on_capture:
            self.on_capture(event)
        return result

    def _emit(self, event: CaptureEvent) -> None:
        if self.sink_path:
            self.sink_path.parent.mkdir(parents=True, exist_ok=True)
            with self.sink_path.open("a") as f:
                f.write(json.dumps(event.to_dict()) + "\n")
        if self.sink_url:
            try:
                httpx.post(self.sink_url, json=event.to_dict(), timeout=5.0)
            except Exception:
                pass

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
