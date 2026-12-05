"""LLM-as-judge with rubric scoring + optional calibration against public judgments."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from astra.adapters.base import ChatMessage, LLMAdapter

DEFAULT_RUBRIC = """You are an impartial evaluator. Score the ASSISTANT answer for the USER question.
Rubric dimensions (integer 1-5 each):
- helpfulness: does it answer the question usefully?
- faithfulness: is it consistent with any provided CONTEXT? (5 if no context)
- clarity: is it clear and well-structured?

Return ONLY compact JSON: {"helpfulness":N,"faithfulness":N,"clarity":N,"notes":"..."}"""


@dataclass
class JudgeCase:
    prompt_id: str
    baseline_scores: dict[str, float]
    candidate_scores: dict[str, float]
    baseline_total: float
    candidate_total: float
    delta: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class JudgeSummary:
    n: int
    mean_baseline: float
    mean_candidate: float
    mean_delta: float
    fraction_regressed: float
    significant: bool
    delta_threshold: float
    cases: list[JudgeCase]
    calibration: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_scores(text: str) -> dict[str, float]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return {"helpfulness": 3.0, "faithfulness": 3.0, "clarity": 3.0}
        try:
            data = json.loads(m.group(0))
        except Exception:
            return {"helpfulness": 3.0, "faithfulness": 3.0, "clarity": 3.0}
    out = {}
    for k in ("helpfulness", "faithfulness", "clarity"):
        try:
            out[k] = float(max(1, min(5, int(data.get(k, 3)))))
        except Exception:
            out[k] = 3.0
    return out


def score_response(
    judge: LLMAdapter,
    *,
    question: str,
    answer: str,
    context: str | None = None,
    temperature: float = 0.0,
) -> dict[str, float]:
    user = f"USER: {question}\n"
    if context:
        user += f"CONTEXT: {context}\n"
    user += f"ASSISTANT: {answer}\n\nScores JSON:"
    messages = [
        ChatMessage(role="system", content=DEFAULT_RUBRIC),
        ChatMessage(role="user", content=user),
    ]
    result = judge.generate(messages, temperature=temperature, max_tokens=128)
    return _parse_scores(result.text)


def run_judge(
    judge: LLMAdapter,
    *,
    prompt_ids: list[str],
    questions: list[str],
    baseline_answers: list[str],
    candidate_answers: list[str],
    contexts: list[str | None] | None = None,
    delta_threshold: float = -0.4,
    regress_fraction_threshold: float = 0.25,
    calibration: dict[str, Any] | None = None,
) -> JudgeSummary:
    n = len(questions)
    contexts = contexts or [None] * n
    cases: list[JudgeCase] = []
    deltas: list[float] = []
    base_totals: list[float] = []
    cand_totals: list[float] = []

    for i in range(n):
        b = score_response(
            judge, question=questions[i], answer=baseline_answers[i], context=contexts[i]
        )
        c = score_response(
            judge,
            question=questions[i],
            answer=candidate_answers[i],
            context=contexts[i],
        )
        bt = sum(b.values()) / len(b)
        ct = sum(c.values()) / len(c)
        delta = ct - bt
        deltas.append(delta)
        base_totals.append(bt)
        cand_totals.append(ct)
        cases.append(
            JudgeCase(
                prompt_id=prompt_ids[i],
                baseline_scores=b,
                candidate_scores=c,
                baseline_total=bt,
                candidate_total=ct,
                delta=delta,
            )
        )

    mean_delta = float(sum(deltas) / max(n, 1))
    frac_reg = sum(1 for d in deltas if d <= delta_threshold) / max(n, 1)
    return JudgeSummary(
        n=n,
        mean_baseline=float(sum(base_totals) / max(n, 1)),
        mean_candidate=float(sum(cand_totals) / max(n, 1)),
        mean_delta=mean_delta,
        fraction_regressed=frac_reg,
        significant=frac_reg >= regress_fraction_threshold or mean_delta <= delta_threshold,
        delta_threshold=delta_threshold,
        cases=cases,
        calibration=calibration,
    )


def agreement_with_preferences(
    pairs: list[dict[str, Any]],
    judge: LLMAdapter,
    *,
    limit: int = 50,
) -> dict[str, Any]:
    """
    pairs: [{question, answer_a, answer_b, winner: 'a'|'b'|'tie'}, ...]
    from public preference data (e.g. MT-Bench judgments).
    Returns agreement rate of local judge vs human winner.
    """
    correct = 0
    used = 0
    ties_skipped = 0
    for row in pairs[:limit]:
        winner = str(row.get("winner", "")).lower()
        if winner not in {"a", "b"}:
            ties_skipped += 1
            continue
        q = row["question"]
        sa = score_response(judge, question=q, answer=row["answer_a"])
        sb = score_response(judge, question=q, answer=row["answer_b"])
        ta = sum(sa.values())
        tb = sum(sb.values())
        pred = "a" if ta > tb else "b" if tb > ta else "tie"
        if pred == winner:
            correct += 1
        used += 1
    return {
        "n_scored": used,
        "n_ties_skipped": ties_skipped,
        "agreement": (correct / used) if used else None,
        "correct": correct,
        "judge_model": getattr(judge, "name", "unknown"),
        "source": "public preference pairs",
    }
