"""Astra SDK client for capturing LLM inferences."""

import time
from typing import Any, Dict, Optional
from uuid import UUID

import httpx

from astra.models import InferenceProvider, InferenceRecord


class AstraClient:
    """Client for capturing and sending LLM inference data to Astra."""

    def __init__(
        self,
        project_id: str,
        api_url: str = "http://localhost:8000",
        environment: str = "production",
        api_key: Optional[str] = None,
    ):
        self.project_id = project_id
        self.api_url = api_url.rstrip("/")
        self.environment = environment
        self.api_key = api_key
        self._client = httpx.Client(timeout=10.0)

    def capture(
        self,
        provider: InferenceProvider,
        model: str,
        prompt: str,
        response: str,
        latency_ms: float,
        cost_usd: Optional[float] = None,
        tokens_prompt: Optional[int] = None,
        tokens_completion: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UUID:
        """Capture a single LLM inference."""
        record = InferenceRecord(
            project_id=self.project_id,
            environment=self.environment,
            provider=provider,
            model=model,
            prompt=prompt,
            response=response,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            tokens_prompt=tokens_prompt,
            tokens_completion=tokens_completion,
            metadata=metadata or {},
        )

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            resp = self._client.post(
                f"{self.api_url}/api/v1/inferences",
                json=record.model_dump(mode="json"),
                headers=headers,
            )
            resp.raise_for_status()
            return record.id
        except Exception as e:
            print(f"Failed to capture inference: {e}")
            return record.id

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._client.close()
