"""Regression evaluation runner that orchestrates all checks."""

import asyncio
from typing import AsyncIterator, List
from uuid import uuid4

from astra.evaluator.deterministic import DeterministicChecker
from astra.evaluator.distribution import DistributionShiftDetector
from astra.judge.judge import LLMJudge
from astra.models import (
    EvalProgress,
    InferenceProvider,
    RegressionCheckResult,
    RegressionCheckType,
    RegressionReport,
)


class RegressionRunner:
    """Orchestrate all regression checks and produce a report."""

    def __init__(
        self,
        judge_model: str = "qwen2.5:0.5b",
        judge_provider: InferenceProvider = InferenceProvider.OLLAMA,
    ):
        self.distribution_detector = DistributionShiftDetector()
        self.deterministic_checker = DeterministicChecker()
        self.judge = LLMJudge(model=judge_model, provider=judge_provider)

    async def run_evaluation(
        self,
        project_id: str,
        suite_id: str,
        baseline_model: str,
        candidate_model: str,
        baseline_prompts: List[str],
        baseline_responses: List[str],
        candidate_prompts: List[str],
        candidate_responses: List[str],
    ) -> AsyncIterator[EvalProgress]:
        """
        Run a full regression evaluation with progress updates.

        Yields progress updates via SSE.
        """
        eval_id = uuid4()
        total_cases = len(candidate_prompts)

        yield EvalProgress(
            eval_id=eval_id,
            total_cases=total_cases,
            completed_cases=0,
            current_check="Starting evaluation",
            status="running",
        )

        checks: List[RegressionCheckResult] = []

        yield EvalProgress(
            eval_id=eval_id,
            total_cases=total_cases,
            completed_cases=0,
            current_check="Distribution shift detection",
            status="running",
        )

        try:
            shift_detected, mmd, p_value = self.distribution_detector.detect_shift(
                baseline_responses,
                candidate_responses,
                alpha=0.05,
                n_permutations=500,
            )

            checks.append(
                RegressionCheckResult(
                    check_type=RegressionCheckType.DISTRIBUTION_SHIFT,
                    passed=not shift_detected,
                    score=mmd,
                    p_value=p_value,
                    details={
                        "mmd_statistic": mmd,
                        "p_value": p_value,
                        "alpha": 0.05,
                    },
                    message=f"Distribution shift {'detected' if shift_detected else 'not detected'} (MMD={mmd:.4f}, p={p_value:.4f})",
                )
            )
        except Exception as e:
            checks.append(
                RegressionCheckResult(
                    check_type=RegressionCheckType.DISTRIBUTION_SHIFT,
                    passed=False,
                    details={"error": str(e)},
                    message=f"Distribution check failed: {str(e)}",
                )
            )

        yield EvalProgress(
            eval_id=eval_id,
            total_cases=total_cases,
            completed_cases=int(total_cases * 0.33),
            current_check="Deterministic checks",
            status="running",
        )

        try:
            det_results = self.deterministic_checker.run_all_checks(
                baseline_responses,
                candidate_responses,
            )

            for check_name, (passed, details) in det_results.items():
                checks.append(
                    RegressionCheckResult(
                        check_type=RegressionCheckType.DETERMINISTIC,
                        passed=passed,
                        details=details,
                        message=f"{check_name}: {'passed' if passed else 'failed'}",
                    )
                )
        except Exception as e:
            checks.append(
                RegressionCheckResult(
                    check_type=RegressionCheckType.DETERMINISTIC,
                    passed=False,
                    details={"error": str(e)},
                    message=f"Deterministic checks failed: {str(e)}",
                )
            )

        yield EvalProgress(
            eval_id=eval_id,
            total_cases=total_cases,
            completed_cases=int(total_cases * 0.66),
            current_check="LLM judge evaluation",
            status="running",
        )

        try:
            baseline_judgments = self.judge.judge_batch(baseline_prompts, baseline_responses)
            candidate_judgments = self.judge.judge_batch(candidate_prompts, candidate_responses)

            baseline_scores = [score for score, _ in baseline_judgments]
            candidate_scores = [score for score, _ in candidate_judgments]

            passed, judge_details = self.judge.compare_quality(
                baseline_scores,
                candidate_scores,
                threshold=0.3,
            )

            checks.append(
                RegressionCheckResult(
                    check_type=RegressionCheckType.LLM_JUDGE,
                    passed=passed,
                    score=judge_details["candidate_mean_score"],
                    details=judge_details,
                    message=f"LLM judge: baseline={judge_details['baseline_mean_score']:.2f}, candidate={judge_details['candidate_mean_score']:.2f}",
                )
            )
        except Exception as e:
            checks.append(
                RegressionCheckResult(
                    check_type=RegressionCheckType.LLM_JUDGE,
                    passed=False,
                    details={"error": str(e)},
                    message=f"LLM judge failed: {str(e)}",
                )
            )

        overall_passed = all(check.passed for check in checks)

        failed_checks = [c for c in checks if not c.passed]
        if failed_checks:
            summary = f"Regression detected: {len(failed_checks)}/{len(checks)} checks failed"
        else:
            summary = f"No regression detected: all {len(checks)} checks passed"

        report = RegressionReport(
            project_id=project_id,
            suite_id=suite_id,
            baseline_model=baseline_model,
            candidate_model=candidate_model,
            checks=checks,
            overall_passed=overall_passed,
            summary=summary,
        )

        yield EvalProgress(
            eval_id=eval_id,
            total_cases=total_cases,
            completed_cases=total_cases,
            current_check="Completed",
            status="completed",
        )

        yield report
