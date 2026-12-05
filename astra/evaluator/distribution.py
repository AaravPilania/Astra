"""Distribution shift detection using embeddings and statistical tests."""

from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import rbf_kernel


class DistributionShiftDetector:
    """Detect distribution shifts using MMD and permutation tests."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the detector.

        Args:
            model_name: Sentence transformer model name
        """
        self.encoder = SentenceTransformer(model_name)

    def embed_responses(self, responses: List[str]) -> NDArray:
        """Embed responses using sentence transformers."""
        return self.encoder.encode(responses, show_progress_bar=False)

    def compute_mmd(
        self,
        X: NDArray,
        Y: NDArray,
        gamma: float = 1.0,
    ) -> float:
        """
        Compute Maximum Mean Discrepancy (MMD) between two distributions.

        Args:
            X: Baseline embeddings (n_samples, dim)
            Y: Candidate embeddings (m_samples, dim)
            gamma: RBF kernel bandwidth parameter

        Returns:
            MMD statistic
        """
        K_XX = rbf_kernel(X, X, gamma=gamma)
        K_YY = rbf_kernel(Y, Y, gamma=gamma)
        K_XY = rbf_kernel(X, Y, gamma=gamma)

        m, n = len(X), len(Y)

        mmd = (
            (K_XX.sum() - np.trace(K_XX)) / (m * (m - 1))
            + (K_YY.sum() - np.trace(K_YY)) / (n * (n - 1))
            - 2 * K_XY.sum() / (m * n)
        )

        return float(mmd)

    def permutation_test(
        self,
        baseline_responses: List[str],
        candidate_responses: List[str],
        n_permutations: int = 1000,
        gamma: float = 1.0,
        random_seed: int = 42,
    ) -> Tuple[float, float]:
        """
        Two-sample permutation test for distribution shift.

        Args:
            baseline_responses: Baseline response texts
            candidate_responses: Candidate response texts
            n_permutations: Number of permutations for the test
            gamma: RBF kernel bandwidth
            random_seed: Random seed for reproducibility

        Returns:
            (mmd_statistic, p_value)
        """
        rng = np.random.RandomState(random_seed)

        X = self.embed_responses(baseline_responses)
        Y = self.embed_responses(candidate_responses)

        observed_mmd = self.compute_mmd(X, Y, gamma=gamma)

        pooled = np.vstack([X, Y])
        m = len(X)
        n = len(Y)

        null_mmds = []
        for _ in range(n_permutations):
            perm_indices = rng.permutation(m + n)
            X_perm = pooled[perm_indices[:m]]
            Y_perm = pooled[perm_indices[m:]]
            null_mmd = self.compute_mmd(X_perm, Y_perm, gamma=gamma)
            null_mmds.append(null_mmd)

        null_mmds = np.array(null_mmds)
        p_value = float((null_mmds >= observed_mmd).sum() / n_permutations)

        return observed_mmd, p_value

    def detect_shift(
        self,
        baseline_responses: List[str],
        candidate_responses: List[str],
        alpha: float = 0.05,
        n_permutations: int = 1000,
    ) -> Tuple[bool, float, float]:
        """
        Detect distribution shift between baseline and candidate.

        Args:
            baseline_responses: Baseline response texts
            candidate_responses: Candidate response texts
            alpha: Significance level
            n_permutations: Number of permutations

        Returns:
            (shift_detected, mmd_statistic, p_value)
        """
        mmd, p_value = self.permutation_test(
            baseline_responses,
            candidate_responses,
            n_permutations=n_permutations,
        )

        shift_detected = p_value < alpha

        return shift_detected, mmd, p_value
