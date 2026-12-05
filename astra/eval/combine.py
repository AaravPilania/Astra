"""Combine shift / judge / deterministic signals into an alert decision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from astra.eval.deterministic import DeterministicSummary
from astra.eval.judge import JudgeSummary
from astra.eval.shift import ShiftResult


@dataclass
class CombinedDecision:
    drifted: bool
    severity: str  # clean | watch | drift | severe
    votes: dict[str, bool]
    reasons: list[str]
    scores: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


def combine_signals(
    shift: ShiftResult,
    judge: JudgeSummary | None,
    deterministic: DeterministicSummary,
) -> CombinedDecision:
    votes = {
        "shift": bool(shift.significant),
        "deterministic": bool(deterministic.significant),
        "judge": bool(judge.significant) if judge else False,
    }
    reasons: list[str] = []
    if shift.significant:
        reasons.append(
            f"embedding shift (MMD={shift.mmd:.4f}, p={shift.mmd_pvalue:.3f}, "
            f"AUC={shift.classifier_auc:.3f})"
        )
    if deterministic.significant:
        reasons.append(
            f"deterministic fail_rate={deterministic.fail_rate:.2%} "
            f"(json={deterministic.json_fail_rate:.2%}, "
            f"refusal_delta={deterministic.refusal_delta:+.2%})"
        )
    if judge and judge.significant:
        reasons.append(
            f"judge mean_delta={judge.mean_delta:+.3f}, "
            f"frac_regressed={judge.fraction_regressed:.2%}"
        )

    n_votes = sum(votes.values())
    if n_votes == 0:
        severity = "clean"
    elif n_votes == 1:
        severity = "watch"
    elif n_votes == 2:
        severity = "drift"
    else:
        severity = "severe"

    # Alert on watch+ when any strong signal fires; "drifted" means actionable.
    drifted = n_votes >= 1 and (
        votes["shift"] or votes["deterministic"] or (judge is not None and votes["judge"])
    )
    # Soften: single weak judge-only without calibration agreement can be watch-only.
    if n_votes == 1 and votes["judge"] and not votes["shift"] and not votes["deterministic"]:
        drifted = True
        severity = "watch"

    scores = {
        "mmd": shift.mmd,
        "mmd_pvalue": shift.mmd_pvalue,
        "classifier_auc": shift.classifier_auc,
        "mean_cosine": shift.mean_cosine,
        "deterministic_fail_rate": deterministic.fail_rate,
        "judge_mean_delta": judge.mean_delta if judge else 0.0,
        "judge_frac_regressed": judge.fraction_regressed if judge else 0.0,
    }
    return CombinedDecision(
        drifted=drifted,
        severity=severity,
        votes=votes,
        reasons=reasons or ["no signal exceeded threshold"],
        scores=scores,
    )


def baseline_exact_match(baseline: list[str], candidate: list[str]) -> dict[str, Any]:
    n = max(len(baseline), 1)
    matches = sum(1 for a, b in zip(baseline, candidate) if a.strip() == b.strip())
    rate = matches / n
    # Naive detector: flag if exact-match rate drops below 0.85
    return {
        "exact_match_rate": rate,
        "detected": rate < 0.85,
        "name": "exact_match_threshold",
    }


def baseline_cosine_threshold(
    mean_cosine: float, threshold: float = 0.90
) -> dict[str, Any]:
    return {
        "mean_cosine": mean_cosine,
        "threshold": threshold,
        "detected": mean_cosine < threshold,
        "name": "cosine_threshold",
    }
