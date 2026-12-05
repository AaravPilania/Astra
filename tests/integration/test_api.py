"""Integration tests for the API."""

import pytest
from fastapi.testclient import TestClient
from uuid import uuid4

from astra.api.app import app
from astra.models import InferenceProvider, InferenceRecord, TestCase, TestSuite


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestAPIIntegration:
    """Test API integration."""

    def test_health_endpoint(self, client):
        """Test health check."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_create_inference(self, client):
        """Test creating an inference record."""
        record = InferenceRecord(
            project_id="test-project",
            provider=InferenceProvider.OPENAI,
            model="gpt-4",
            prompt="Test prompt",
            response="Test response",
            latency_ms=100.0,
        )

        response = client.post("/api/v1/inferences", json=record.model_dump(mode="json"))

        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert data["status"] == "created"

    def test_create_test_suite(self, client):
        """Test creating a test suite."""
        suite = TestSuite(
            name="Test Suite",
            description="A test suite",
            project_id="test-project",
            test_cases=[
                TestCase(
                    suite_id=uuid4(),
                    prompt="Test prompt 1",
                    expected_response="Expected 1",
                ),
                TestCase(
                    suite_id=uuid4(),
                    prompt="Test prompt 2",
                    expected_response="Expected 2",
                ),
            ],
        )

        response = client.post("/api/v1/suites", json=suite.model_dump(mode="json"))

        assert response.status_code == 200
        data = response.json()
        assert "id" in data

    def test_get_suites_by_project(self, client):
        """Test retrieving suites by project."""
        response = client.get("/api/v1/suites/project/test-project")

        assert response.status_code == 200
        suites = response.json()
        assert isinstance(suites, list)
