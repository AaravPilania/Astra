"""Tests for distribution shift detection."""

import numpy as np
import pytest

from astra.evaluator.distribution import DistributionShiftDetector


class TestDistributionShiftDetector:
    """Test distribution shift detection."""

    @pytest.fixture
    def detector(self):
        return DistributionShiftDetector()

    def test_embed_responses(self, detector):
        """Test response embedding."""
        responses = ["Hello world", "Goodbye world", "Test response"]
        embeddings = detector.embed_responses(responses)

        assert embeddings.shape[0] == len(responses)
        assert embeddings.shape[1] > 0

    def test_compute_mmd_identical(self, detector):
        """Test MMD for identical distributions."""
        X = np.random.randn(50, 10)
        mmd = detector.compute_mmd(X, X)

        assert isinstance(mmd, float)
        assert abs(mmd) < 0.1

    def test_compute_mmd_different(self, detector):
        """Test MMD for different distributions."""
        X = np.random.randn(50, 10)
        Y = np.random.randn(50, 10) + 5.0

        mmd = detector.compute_mmd(X, Y, gamma=0.1)

        assert mmd > 0.0

    def test_detect_shift_no_shift(self, detector):
        """Test detection on identical responses."""
        responses = ["This is a test response"] * 20

        shift_detected, mmd, p_value = detector.detect_shift(
            responses, responses, alpha=0.05, n_permutations=100
        )

        assert not shift_detected
        assert p_value > 0.05

    def test_detect_shift_with_shift(self, detector):
        """Test detection on different responses."""
        baseline = ["This is a good response"] * 20
        candidate = ["Bad response"] * 20

        shift_detected, mmd, p_value = detector.detect_shift(
            baseline, candidate, alpha=0.05, n_permutations=100
        )

        assert shift_detected or p_value < 0.1
