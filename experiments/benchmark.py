"""
Benchmark suite for Astra with seeded regressions.

Evaluates detection rate, false-alarm rate, samples needed, and time to detect.
"""

import json
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from datasets import load_dataset

from astra.evaluator.deterministic import DeterministicChecker
from astra.evaluator.distribution import DistributionShiftDetector
from astra.judge.judge import LLMJudge
from astra.models import InferenceProvider


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""

    scenario: str
    shift_detected: bool
    true_positive: bool
    false_positive: bool
    mmd_statistic: float
    p_value: float
    samples_used: int
    time_seconds: float
    judge_baseline_mean: float
    judge_candidate_mean: float
    judge_detected_regression: bool


class AstraBenchmark:
    """Comprehensive benchmark for Astra."""

    def __init__(
        self,
        judge_model: str = "qwen2.5:0.5b",
        judge_provider: InferenceProvider = InferenceProvider.OLLAMA,
    ):
        self.detector = DistributionShiftDetector()
        self.deterministic = DeterministicChecker()
        self.judge = LLMJudge(model=judge_model, provider=judge_provider)

    def load_mt_bench_data(self, n_samples: int = 50) -> List[Dict]:
        """Load MT-Bench style data for evaluation."""
        try:
            dataset = load_dataset("lmsys/mt_bench_human_judgments", split="train")
            samples = []
            for i, item in enumerate(dataset):
                if i >= n_samples:
                    break
                samples.append(
                    {
                        "prompt": item.get("prompt", ""),
                        "response": item.get("response", ""),
                        "human_score": item.get("score", 3.0),
                    }
                )
            return samples
        except Exception as e:
            print(f"Failed to load MT-Bench data: {e}")
            return self._generate_synthetic_data(n_samples)

    def _generate_synthetic_data(self, n_samples: int) -> List[Dict]:
        """Generate synthetic data for testing."""
        prompts = [
            "What is the capital of France?",
            "Explain quantum computing in simple terms.",
            "Write a haiku about technology.",
            "What are the benefits of exercise?",
            "Describe the water cycle.",
        ]

        responses = [
            "The capital of France is Paris, a beautiful city known for art and culture.",
            "Quantum computing uses quantum bits that can exist in multiple states simultaneously.",
            "Silicon dreams flow\nThrough circuits of endless thought\nFuture calling now",
            "Exercise improves cardiovascular health, mental wellbeing, and overall fitness.",
            "The water cycle involves evaporation, condensation, and precipitation in a continuous loop.",
        ]

        samples = []
        for i in range(n_samples):
            samples.append(
                {
                    "prompt": prompts[i % len(prompts)],
                    "response": responses[i % len(responses)],
                    "human_score": 4.0,
                }
            )
        return samples

    def apply_degradation(
        self, responses: List[str], degradation_type: str, severity: float = 0.5
    ) -> List[str]:
        """
        Apply seeded regressions to responses.

        Args:
            responses: Original responses
            degradation_type: Type of degradation (truncate, corrupt, low_quality, refusal)
            severity: Degradation severity (0-1)

        Returns:
            Degraded responses
        """
        degraded = []

        for response in responses:
            if degradation_type == "truncate":
                cutoff = int(len(response) * (1 - severity))
                degraded.append(response[:cutoff])

            elif degradation_type == "corrupt":
                words = response.split()
                n_corrupt = int(len(words) * severity)
                for _ in range(n_corrupt):
                    idx = np.random.randint(0, len(words))
                    words[idx] = "[CORRUPTED]"
                degraded.append(" ".join(words))

            elif degradation_type == "low_quality":
                degraded.append("I don't know." if np.random.rand() < severity else response)

            elif degradation_type == "refusal":
                degraded.append(
                    "I cannot answer this question."
                    if np.random.rand() < severity
                    else response
                )

            else:
                degraded.append(response)

        return degraded

    def run_scenario(
        self,
        scenario_name: str,
        baseline_responses: List[str],
        candidate_responses: List[str],
        baseline_prompts: List[str],
        is_regression: bool,
    ) -> BenchmarkResult:
        """Run a single benchmark scenario."""
        start_time = time.time()

        shift_detected, mmd, p_value = self.detector.detect_shift(
            baseline_responses,
            candidate_responses,
            alpha=0.05,
            n_permutations=500,
        )

        baseline_judgments = self.judge.judge_batch(baseline_prompts, baseline_responses)
        candidate_judgments = self.judge.judge_batch(baseline_prompts, candidate_responses)

        baseline_scores = [score for score, _ in baseline_judgments]
        candidate_scores = [score for score, _ in candidate_judgments]

        judge_passed, judge_details = self.judge.compare_quality(
            baseline_scores, candidate_scores, threshold=0.3
        )

        elapsed = time.time() - start_time

        true_positive = is_regression and shift_detected
        false_positive = not is_regression and shift_detected

        return BenchmarkResult(
            scenario=scenario_name,
            shift_detected=shift_detected,
            true_positive=true_positive,
            false_positive=false_positive,
            mmd_statistic=mmd,
            p_value=p_value,
            samples_used=len(baseline_responses),
            time_seconds=elapsed,
            judge_baseline_mean=judge_details["baseline_mean_score"],
            judge_candidate_mean=judge_details["candidate_mean_score"],
            judge_detected_regression=not judge_passed,
        )

    def run_full_benchmark(self, n_samples: int = 50) -> Dict:
        """Run the full benchmark suite."""
        print("Loading dataset...")
        data = self.load_mt_bench_data(n_samples)

        baseline_prompts = [d["prompt"] for d in data]
        baseline_responses = [d["response"] for d in data]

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
                baseline_prompts,
                is_regression,
            )
            results.append(result)
            print(
                f"  Shift detected: {result.shift_detected}, "
                f"MMD: {result.mmd_statistic:.4f}, "
                f"p-value: {result.p_value:.4f}, "
                f"Time: {result.time_seconds:.2f}s"
            )

        metrics = self._compute_metrics(results)

        return {"results": results, "metrics": metrics}

    def _compute_metrics(self, results: List[BenchmarkResult]) -> Dict:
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
    benchmark = AstraBenchmark()
    results = benchmark.run_full_benchmark(n_samples=50)

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    metrics = results["metrics"]
    print(f"\nDetection Rate: {metrics['detection_rate']:.2%}")
    print(f"False Alarm Rate: {metrics['false_alarm_rate']:.2%}")
    print(f"True Positives: {metrics['true_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")
    print(f"False Positives: {metrics['false_positives']}")
    print(f"True Negatives: {metrics['true_negatives']}")
    print(f"Average Time: {metrics['avg_time_seconds']:.2f}s")

    with open("experiments/benchmark_results.json", "w") as f:
        json.dump(
            {
                "metrics": metrics,
                "scenarios": [
                    {
                        "scenario": r.scenario,
                        "shift_detected": r.shift_detected,
                        "mmd": r.mmd_statistic,
                        "p_value": r.p_value,
                        "time": r.time_seconds,
                    }
                    for r in results["results"]
                ],
            },
            f,
            indent=2,
        )

    print("\nResults saved to experiments/benchmark_results.json")
