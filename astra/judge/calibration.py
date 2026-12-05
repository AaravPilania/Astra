"""Judge calibration using human-labeled data."""

from typing import List, Tuple

import numpy as np
from sklearn.metrics import cohen_kappa_score, mean_absolute_error


class JudgeCalibrator:
    """Calibrate LLM judge against human labels."""

    def __init__(self):
        self.calibration_data = []

    def add_judgments(
        self,
        human_scores: List[float],
        judge_scores: List[float],
    ):
        """Add human and judge scores for calibration."""
        self.calibration_data.extend(zip(human_scores, judge_scores))

    def compute_agreement(self) -> dict:
        """
        Compute agreement metrics between human and judge.

        Returns:
            Dictionary with MAE, correlation, and Cohen's kappa
        """
        if not self.calibration_data:
            return {
                "mae": None,
                "correlation": None,
                "kappa": None,
                "sample_size": 0,
            }

        human_scores = np.array([h for h, _ in self.calibration_data])
        judge_scores = np.array([j for _, j in self.calibration_data])

        mae = mean_absolute_error(human_scores, judge_scores)
        correlation = np.corrcoef(human_scores, judge_scores)[0, 1]

        human_rounded = np.round(human_scores).astype(int)
        judge_rounded = np.round(judge_scores).astype(int)
        kappa = cohen_kappa_score(human_rounded, judge_rounded)

        return {
            "mae": float(mae),
            "correlation": float(correlation),
            "kappa": float(kappa),
            "sample_size": len(self.calibration_data),
        }

    def is_calibrated(self, mae_threshold: float = 0.5, kappa_threshold: float = 0.6) -> bool:
        """Check if judge is well-calibrated."""
        metrics = self.compute_agreement()
        if metrics["mae"] is None:
            return False
        return metrics["mae"] <= mae_threshold and metrics["kappa"] >= kappa_threshold
