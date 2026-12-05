"""Tests for the SDK client."""

import pytest
from unittest.mock import Mock, patch

from astra.models import InferenceProvider
from astra.sdk.client import AstraClient


class TestAstraClient:
    """Test SDK client."""

    def test_client_initialization(self):
        """Test client initialization."""
        client = AstraClient(
            project_id="test-project",
            api_url="http://localhost:8000",
            environment="test",
        )

        assert client.project_id == "test-project"
        assert client.api_url == "http://localhost:8000"
        assert client.environment == "test"

    @patch("astra.sdk.client.httpx.Client")
    def test_capture_success(self, mock_http_client):
        """Test successful inference capture."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_http_client.return_value.post.return_value = mock_response

        client = AstraClient(project_id="test-project")

        inference_id = client.capture(
            provider=InferenceProvider.OPENAI,
            model="gpt-4",
            prompt="Test prompt",
            response="Test response",
            latency_ms=100.0,
        )

        assert inference_id is not None

    @patch("astra.sdk.client.httpx.Client")
    def test_capture_with_metadata(self, mock_http_client):
        """Test capture with metadata."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_http_client.return_value.post.return_value = mock_response

        client = AstraClient(project_id="test-project")

        metadata = {"user_id": "user123", "session": "abc"}

        inference_id = client.capture(
            provider=InferenceProvider.OPENAI,
            model="gpt-4",
            prompt="Test",
            response="Response",
            latency_ms=50.0,
            metadata=metadata,
        )

        assert inference_id is not None
