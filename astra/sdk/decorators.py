"""Decorators for automatic LLM monitoring."""

import functools
import time
from typing import Any, Callable, Optional

from astra.models import InferenceProvider
from astra.sdk.client import AstraClient


def monitor(
    client: AstraClient,
    provider: InferenceProvider,
    model: str,
    extract_prompt: Optional[Callable[[Any], str]] = None,
    extract_response: Optional[Callable[[Any], str]] = None,
):
    """
    Decorator to automatically monitor LLM calls.

    Usage:
        @monitor(
            client=astra_client,
            provider=InferenceProvider.OPENAI,
            model="gpt-4",
            extract_prompt=lambda args, kwargs: kwargs.get("messages", [])[-1]["content"],
            extract_response=lambda result: result.choices[0].message.content
        )
        def my_llm_call(**kwargs):
            return openai.ChatCompletion.create(**kwargs)
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()

            result = func(*args, **kwargs)

            latency_ms = (time.perf_counter() - start_time) * 1000

            try:
                prompt = extract_prompt(args, kwargs) if extract_prompt else str(kwargs)
                response = extract_response(result) if extract_response else str(result)

                client.capture(
                    provider=provider,
                    model=model,
                    prompt=prompt,
                    response=response,
                    latency_ms=latency_ms,
                )
            except Exception as e:
                print(f"Failed to monitor call: {e}")

            return result

        return wrapper

    return decorator
