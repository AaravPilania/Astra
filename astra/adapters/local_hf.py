"""Local Hugging Face transformers adapter (no API key required)."""

from __future__ import annotations

import time
from typing import Any

import torch

from astra.adapters.base import ChatMessage, GenerationResult

# Prefer tiny instruct models that fit in ~4–8 GB RAM on CPU.
KNOWN_MODELS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "llama3.2-1b": "meta-llama/Llama-3.2-1B-Instruct",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}


class LocalHFAdapter:
    """Generate with a local causal LM via transformers."""

    def __init__(
        self,
        model_id: str = "qwen2.5-0.5b",
        device: str | None = None,
        dtype: str = "float32",
    ) -> None:
        resolved = KNOWN_MODELS.get(model_id, model_id)
        self.model_id = resolved
        self.name = f"hf:{resolved}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(dtype, torch.float32)
        if self.device == "cpu":
            torch_dtype = torch.float32

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved,
            dtype=torch_dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _apply_chat(self, messages: list[ChatMessage]) -> str:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                payload, tokenize=False, add_generation_prompt=True
            )
        parts = []
        for m in messages:
            parts.append(f"{m.role.upper()}: {m.content}")
        parts.append("ASSISTANT:")
        return "\n".join(parts)

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        prompt = self._apply_chat(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        do_sample = temperature > 1e-6
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 0.01)
            gen_kwargs["top_p"] = 0.95

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        new_tokens = out[0][prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if stop:
            for s in stop:
                if s in text:
                    text = text.split(s, 1)[0].strip()

        return GenerationResult(
            text=text,
            model=self.name,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_tokens.shape[0]),
            cost_usd=0.0,
            raw={"backend": "transformers", "device": self.device},
        )


_CACHE: dict[str, LocalHFAdapter] = {}


def get_local_adapter(model_id: str = "qwen2.5-0.5b") -> LocalHFAdapter:
    if model_id not in _CACHE:
        _CACHE[model_id] = LocalHFAdapter(model_id=model_id)
    return _CACHE[model_id]
