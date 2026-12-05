"""Resolve an adapter from a short id, preferring local models when keys are absent."""

from __future__ import annotations

import os

from astra.adapters.base import LLMAdapter
from astra.adapters.local_hf import LocalHFAdapter, get_local_adapter
from astra.adapters.ollama import OllamaAdapter
from astra.adapters.openai_compat import OpenAICompatAdapter


def resolve_adapter(spec: str) -> LLMAdapter:
    """
    Spec forms:
      hf:qwen2.5-0.5b | qwen2.5-0.5b | Qwen/Qwen2.5-0.5B-Instruct
      ollama:qwen2.5:0.5b
      openai:gpt-4o-mini
    """
    if ":" in spec and not spec.startswith("Qwen/") and not spec.startswith("meta-"):
        kind, rest = spec.split(":", 1)
    else:
        kind, rest = "hf", spec

    kind = kind.lower()
    if kind in {"hf", "transformers", "local"}:
        return get_local_adapter(rest)
    if kind == "ollama":
        adapter = OllamaAdapter(model=rest)
        if not adapter.available():
            # Fall back to HF alias of the same family when Ollama is down.
            fallback = rest.split(":")[0].replace(".", "").lower()
            aliases = {
                "qwen25": "qwen2.5-0.5b",
                "qwen2": "qwen2.5-0.5b",
                "llama32": "qwen2.5-0.5b",
            }
            return get_local_adapter(aliases.get(fallback, "qwen2.5-0.5b"))
        return adapter
    if kind in {"openai", "api"}:
        adapter = OpenAICompatAdapter(model=rest)
        if not adapter.available():
            return get_local_adapter("qwen2.5-0.5b")
        return adapter
    raise ValueError(f"Unknown adapter spec: {spec}")


def default_local_spec() -> str:
    if os.environ.get("ASTRA_MODEL"):
        return os.environ["ASTRA_MODEL"]
    ollama = OllamaAdapter()
    if ollama.available():
        return "ollama:qwen2.5:0.5b"
    return "hf:qwen2.5-0.5b"
