"""Tests for deterministic checks."""

import pytest

from astra.evaluator.deterministic import DeterministicChecker


class TestDeterministicChecker:
    """Test deterministic checks."""

    @pytest.fixture
    def checker(self):
        return DeterministicChecker()

    def test_check_json_validity_all_valid(self, checker):
        """Test JSON validity check with valid JSON."""
        responses = ['{"key": "value"}', '{"number": 42}']
        passed, details = checker.check_json_validity(responses)

        assert passed
        assert details["validity_rate"] == 1.0

    def test_check_json_validity_mixed(self, checker):
        """Test JSON validity check with mixed validity."""
        responses = ['{"key": "value"}', "not json", '{"valid": true}']
        passed, details = checker.check_json_validity(responses)

        assert details["validity_rate"] < 1.0

    def test_check_refusal_rate_no_refusals(self, checker):
        """Test refusal rate check with no refusals."""
        responses = ["Here is my answer", "Sure, I can help with that"]
        passed, details = checker.check_refusal_rate(responses)

        assert passed
        assert details["refusal_rate"] == 0.0

    def test_check_refusal_rate_with_refusals(self, checker):
        """Test refusal rate check with refusals."""
        responses = [
            "I cannot answer that",
            "Here is my answer",
            "I'm sorry, I can't help with that",
        ]
        passed, details = checker.check_refusal_rate(responses)

        assert details["refusal_rate"] > 0.0

    def test_check_length_distribution_similar(self, checker):
        """Test length distribution check with similar lengths."""
        baseline = ["Short response"] * 10
        candidate = ["Brief answer"] * 10

        passed, details = checker.check_length_distribution(baseline, candidate, tolerance=0.3)

        assert passed

    def test_check_length_distribution_different(self, checker):
        """Test length distribution check with different lengths."""
        baseline = ["x" * 100] * 10
        candidate = ["y" * 10] * 10

        passed, details = checker.check_length_distribution(baseline, candidate, tolerance=0.3)

        assert not passed
