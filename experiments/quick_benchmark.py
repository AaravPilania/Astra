"""
Quick benchmark for Astra using synthetic data.
Generates baseline metrics without requiring external datasets or Ollama.
"""

import json
import time
from dataclasses import asdict, dataclass
from typing import List

import numpy as np

from astra.evaluator.deterministic import DeterministicChecker
from astra.evaluator.distribution import DistributionShiftDetector


@dataclass
class QuickBenchmarkResult:
    """Result of a single benchmark run."""

    scenario: str
    shift_detected: bool
    true_positive: bool
    false_positive: bool
    mmd_statistic: float
    p_value: float
    samples_used: int
    time_seconds: float


class QuickBenchmark:
    """Quick benchmark for Astra without external dependencies."""

    def __init__(self):
        self.detector = DistributionShiftDetector()
        self.deterministic = DeterministicChecker()

    def generate_synthetic_data(self, n_samples: int = 50) -> List[str]:
        """Generate synthetic high-quality responses."""
        templates = [
            "Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed. It uses statistical techniques to give systems the ability to improve performance on tasks through experience.",
            "Neural networks are computing systems inspired by biological neural networks in animal brains. They consist of interconnected nodes (neurons) organized in layers that process information using dynamic responses to external inputs.",
            "Deep learning uses multiple layers of neural networks to progressively extract higher-level features from raw input. Each layer learns to transform its input data into slightly more abstract representations.",
            "Natural language processing enables computers to understand, interpret, and generate human language. It combines computational linguistics with statistical machine learning and deep learning models.",
            "Computer vision allows machines to derive meaningful information from digital images and videos. It involves acquiring, processing, analyzing and understanding visual data to produce numerical or symbolic information.",
        ]

        responses = []
        for i in range(n_samples):
            base = templates[i % len(templates)]
            variation = f" This is particularly useful in various applications. Example #{i + 1}."
            responses.append(base + variation)
        return responses

    def apply_degradation(
        self, responses: List[str], degradation_type: str, severity: float = 0.5
    ) -> List[str]:
        """Apply seeded regressions to responses."""
        degraded = []
        rng = np.random.RandomState(42)

        for response in responses:
            if degradation_type == "truncate":
                cutoff = int(len(response) * (1 - severity))
                degraded.append(response[:cutoff])

            elif degradation_type == "corrupt":
                words = response.split()
                n_corrupt = int(len(words) * severity)
                indices = rng.choice(len(words), size=n_corrupt, replace=False)
                for idx in indices:
                    words[idx] = "[CORRUPTED]"
                degraded.append(" ".join(words))

            elif degradation_type == "low_quality":
                if rng.rand() < severity:
                    degraded.append("I don't know.")
                else:
                    degraded.append(response)

            elif degradation_type == "refusal":
                if rng.rand() < severity:
                    degraded.append("I cannot answer this question.")
                else:
                    degraded.append(response)

            else:
                degraded.append(response)

        return degraded

    def run_scenario(
        self,
        scenario_name: str,
        baseline_responses: List[str],
        candidate_responses: List[str],
        is_regression: bool,
    ) -> QuickBenchmarkResult:
        """Run a single benchmark scenario."""
        start_time = time.time()

        shift_detected, mmd, p_value = self.detector.detect_shift(
            baseline_responses,
            candidate_responses,
            alpha=0.05,
            n_permutations=200,
        )

        elapsed = time.time() - start_time

        true_positive = is_regression and shift_detected
        false_positive = not is_regression and shift_detected

        return QuickBenchmarkResult(
            scenario=scenario_name,
            shift_detected=shift_detected,
            true_positive=true_positive,
            false_positive=false_positive,
            mmd_statistic=mmd,
            p_value=p_value,
            samples_used=len(baseline_responses),
            time_seconds=elapsed,
        )

    def run_full_benchmark(self, n_samples: int = 50) -> dict:
        """Run the full benchmark suite."""
        print("Generating synthetic data...")
        baseline_responses = self.generate_synthetic_data(n_samples)

        scenarios = [
            ("no_change", baseline_responses, False),
            ("truncate_mild", self.apply_degradation(baseline_responses, "truncate", 0.3), True),
            (
                "truncate_severe",
                self.apply_degradation(baseline_responses, "truncate", 0.6),
                True,
            ),
            ("corrupt_mild", self.apply_degradation(baseline_responses, "corrupt", 0.2), True),
            ("corrupt_severe", self.apply_degradation(baseline_responses, "corrupt", 0.5), True),
            (
                "low_quality",
                self.apply_degradation(baseline_responses, "low_quality", 0.4),
                True,
            ),
            ("refusal", self.apply_degradation(baseline_responses, "refusal", 0.3), True),
        ]

        results = []
        for scenario_name, candidate_responses, is_regression in scenarios:
            print(f"\nRunning scenario: {scenario_name}")
            result = self.run_scenario(
                scenario_name,
                baseline_responses,
                candidate_responses,
                is_regression,
            )
            results.append(result)
            print(
                f"  Shift detected: {result.shift_detected}, "
                f"MMD: {result.mmd_statistic:.4f}, "
                f"p-value: {result.p_value:.3f}, "
                f"Time: {result.time_seconds:.2f}s"
            )

        metrics = self._compute_metrics(results)

        return {"results": results, "metrics": metrics}

    def _compute_metrics(self, results: List[QuickBenchmarkResult]) -> dict:
        """Compute aggregate metrics."""
        regression_scenarios = [r for r in results if r.scenario != "no_change"]
        no_change_scenarios = [r for r in results if r.scenario == "no_change"]

        true_positives = sum(1 for r in regression_scenarios if r.shift_detected)
        false_negatives = sum(1 for r in regression_scenarios if not r.shift_detected)
        false_positives = sum(1 for r in no_change_scenarios if r.shift_detected)
        true_negatives = sum(1 for r in no_change_scenarios if not r.shift_detected)

        detection_rate = (
            true_positives / len(regression_scenarios) if regression_scenarios else 0.0
        )
        false_alarm_rate = (
            false_positives / len(no_change_scenarios) if no_change_scenarios else 0.0
        )

        avg_time = sum(r.time_seconds for r in results) / len(results)

        return {
            "detection_rate": detection_rate,
            "false_alarm_rate": false_alarm_rate,
            "true_positives": true_positives,
            "false_negatives": false_negatives,
            "false_positives": false_positives,
            "true_negatives": true_negatives,
            "avg_time_seconds": avg_time,
        }


if __name__ == "__main__":
    print("=" * 60)
    print("Astra Quick Benchmark (Distribution Shift Only)")
    print("=" * 60)

    benchmark = QuickBenchmark()
    results = benchmark.run_full_benchmark(n_samples=50)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    metrics = results["metrics"]
    print(f"\nDetection Rate: {metrics['detection_rate']:.1%}")
    print(f"False Alarm Rate: {metrics['false_alarm_rate']:.1%}")
    print(f"True Positives: {metrics['true_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")
    print(f"False Positives: {metrics['false_positives']}")
    print(f"True Negatives: {metrics['true_negatives']}")
    print(f"Average Time: {metrics['avg_time_seconds']:.2f}s")

    output_file = "experiments/quick_benchmark_results.json"
    with open(output_file, "w") as f:
        json.dump(
            {
                "metrics": metrics,
                "scenarios": [asdict(r) for r in results["results"]],
            },
            f,
            indent=2,
        )

    print(f"\nResults saved to {output_file}")
    print("\n" + "=" * 60)
