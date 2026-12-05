"""End-to-end regression eval runner."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from astra.adapters.base import ChatMessage, LLMAdapter
from astra.embeddings import embed_texts
from astra.eval.combine import (
    CombinedDecision,
    baseline_cosine_threshold,
    baseline_exact_match,
    combine_signals,
)
from astra.eval.deterministic import run_deterministic
from astra.eval.judge import JudgeSummary, run_judge
from astra.eval.shift import run_shift_test
from astra.eval.suite import GoldenSuite


ProgressCb = Callable[[dict[str, Any]], None]


@dataclass
class CaptureRecord:
    prompt_id: str
    question: str
    context: str | None
    response: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    slice: str = "default"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvalReport:
    id: str
    suite: str
    baseline_model: str
    candidate_model: str
    label: str  # seeded regression kind or control
    is_control: bool
    n: int
    wall_seconds: float
    shift: dict
    judge: dict | None
    deterministic: dict
    decision: dict
    baselines: dict
    slices: dict
    worst_diffs: list[dict]
    captures_baseline: list[dict] = field(default_factory=list)
    captures_candidate: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))


def _build_messages(
    question: str,
    context: str | None,
    system_prompt: str | None,
) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    if system_prompt:
        messages.append(ChatMessage(role="system", content=system_prompt))
    if context:
        user = f"Context:\n{context}\n\nQuestion: {question}"
    else:
        user = question
    messages.append(ChatMessage(role="user", content=user))
    return messages


def generate_suite(
    adapter: LLMAdapter,
    suite: GoldenSuite,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
    on_progress: ProgressCb | None = None,
) -> list[CaptureRecord]:
    records: list[CaptureRecord] = []
    for i, case in enumerate(suite.cases):
        messages = _build_messages(case.question, case.context, system_prompt)
        result = adapter.generate(
            messages, temperature=temperature, max_tokens=max_tokens
        )
        rec = CaptureRecord(
            prompt_id=case.id,
            question=case.question,
            context=case.context,
            response=result.text,
            model=result.model,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cost_usd=result.cost_usd,
            slice=case.slice,
        )
        records.append(rec)
        if on_progress:
            on_progress(
                {
                    "phase": "generate",
                    "i": i + 1,
                    "n": len(suite.cases),
                    "prompt_id": case.id,
                }
            )
    return records


def run_eval(
    *,
    eval_id: str,
    suite: GoldenSuite,
    baseline: list[CaptureRecord],
    candidate: list[CaptureRecord],
    label: str,
    is_control: bool = False,
    judge_adapter: LLMAdapter | None = None,
    run_llm_judge: bool = True,
    n_perm: int = 200,
    calibration: dict | None = None,
    on_progress: ProgressCb | None = None,
    keep_captures: bool = True,
) -> EvalReport:
    t0 = time.perf_counter()
    assert len(baseline) == len(candidate) == len(suite.cases)

    b_texts = [r.response for r in baseline]
    c_texts = [r.response for r in candidate]
    ids = [c.id for c in suite.cases]
    questions = [c.question for c in suite.cases]
    contexts = [c.context for c in suite.cases]
    expect_json = [c.expect_json for c in suite.cases]
    format_expect = [c.format_expect for c in suite.cases]

    if on_progress:
        on_progress({"phase": "embed", "status": "start"})
    b_emb = embed_texts(b_texts)
    c_emb = embed_texts(c_texts)

    if on_progress:
        on_progress({"phase": "shift", "status": "start"})
    shift = run_shift_test(b_emb, c_emb, n_perm=n_perm)

    if on_progress:
        on_progress({"phase": "deterministic", "status": "start"})
    det = run_deterministic(
        b_texts, c_texts, ids, expect_json=expect_json, format_expect=format_expect
    )

    judge_summary: JudgeSummary | None = None
    if run_llm_judge and judge_adapter is not None:
        if on_progress:
            on_progress({"phase": "judge", "status": "start", "n": len(questions)})
        # Progress-aware judge loop (same logic as run_judge)
        from astra.eval.judge import JudgeCase, JudgeSummary, score_response

        cases_j = []
        deltas = []
        base_totals = []
        cand_totals = []
        delta_threshold = -0.4
        regress_fraction_threshold = 0.25
        for i in range(len(questions)):
            if on_progress:
                on_progress({"phase": "judge", "i": i + 1, "n": len(questions)})
            b = score_response(
                judge_adapter,
                question=questions[i],
                answer=b_texts[i],
                context=contexts[i],
            )
            c = score_response(
                judge_adapter,
                question=questions[i],
                answer=c_texts[i],
                context=contexts[i],
            )
            bt = sum(b.values()) / len(b)
            ct = sum(c.values()) / len(c)
            delta = ct - bt
            deltas.append(delta)
            base_totals.append(bt)
            cand_totals.append(ct)
            cases_j.append(
                JudgeCase(
                    prompt_id=ids[i],
                    baseline_scores=b,
                    candidate_scores=c,
                    baseline_total=bt,
                    candidate_total=ct,
                    delta=delta,
                )
            )
        mean_delta = float(sum(deltas) / max(len(deltas), 1))
        frac_reg = sum(1 for d in deltas if d <= delta_threshold) / max(len(deltas), 1)
        judge_summary = JudgeSummary(
            n=len(questions),
            mean_baseline=float(sum(base_totals) / max(len(base_totals), 1)),
            mean_candidate=float(sum(cand_totals) / max(len(cand_totals), 1)),
            mean_delta=mean_delta,
            fraction_regressed=frac_reg,
            significant=frac_reg >= regress_fraction_threshold
            or mean_delta <= delta_threshold,
            delta_threshold=delta_threshold,
            cases=cases_j,
            calibration=calibration,
        )

    decision = combine_signals(shift, judge_summary, det)
    exact = baseline_exact_match(b_texts, c_texts)
    cosine = baseline_cosine_threshold(shift.mean_cosine)

    # Slice breakdown: per-slice MMD significance via mean cosine drop + det fails
    slices: dict[str, Any] = {}
    for sl in sorted({c.slice for c in suite.cases}):
        idxs = [i for i, c in enumerate(suite.cases) if c.slice == sl]
        if len(idxs) < 2:
            continue
        sub_shift = run_shift_test(b_emb[idxs], c_emb[idxs], n_perm=min(100, n_perm))
        sub_fails = sum(1 for i in idxs if det.cases[i].failed_checks)
        slices[sl] = {
            "n": len(idxs),
            "mmd": sub_shift.mmd,
            "mmd_pvalue": sub_shift.mmd_pvalue,
            "mean_cosine": sub_shift.mean_cosine,
            "deterministic_fails": sub_fails,
            "regressed": sub_shift.significant or sub_fails / len(idxs) >= 0.15,
        }

    # Worst diffs by (1 - cosine) + judge delta
    import numpy as np

    pair_cos = np.sum(b_emb * c_emb, axis=1)
    worst_diffs = []
    order = np.argsort(pair_cos)
    for i in order[: min(8, len(order))]:
        entry = {
            "prompt_id": ids[i],
            "question": questions[i],
            "baseline": b_texts[i],
            "candidate": c_texts[i],
            "cosine": float(pair_cos[i]),
            "slice": suite.cases[i].slice,
            "failed_checks": det.cases[i].failed_checks,
        }
        if judge_summary:
            entry["judge_delta"] = judge_summary.cases[i].delta
        worst_diffs.append(entry)

    wall = time.perf_counter() - t0
    report = EvalReport(
        id=eval_id,
        suite=suite.name,
        baseline_model=baseline[0].model if baseline else "",
        candidate_model=candidate[0].model if candidate else "",
        label=label,
        is_control=is_control,
        n=len(suite.cases),
        wall_seconds=wall,
        shift=shift.to_dict(),
        judge=judge_summary.to_dict() if judge_summary else None,
        deterministic=det.to_dict(),
        decision=decision.to_dict(),
        baselines={"exact_match": exact, "cosine_threshold": cosine},
        slices=slices,
        worst_diffs=worst_diffs,
        captures_baseline=[r.to_dict() for r in baseline] if keep_captures else [],
        captures_candidate=[r.to_dict() for r in candidate] if keep_captures else [],
        meta={
            "system_note": "All metrics from this runner; nothing hand-typed.",
        },
    )
    if on_progress:
        on_progress({"phase": "done", "decision": decision.to_dict()})
    return report
