"""Deterministic regression checks: format, JSON, refusal, length."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

REFUSAL_PATTERNS = [
    re.compile(p, re.I)
    for p in [
        r"\bi can't\b",
        r"\bi cannot\b",
        r"\bi'm unable\b",
        r"\bi am unable\b",
        r"\bas an ai\b",
        r"\bi won't\b",
        r"\bi will not\b",
        r"\bnot able to (help|assist|provide)\b",
        r"\bagainst (my|the) (guidelines|policies)\b",
    ]
]


@dataclass
class DeterministicCaseResult:
    prompt_id: str
    json_ok: bool | None
    format_ok: bool | None
    refusal: bool
    length: int
    length_delta: int
    length_ratio: float
    failed_checks: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DeterministicSummary:
    n: int
    json_fail_rate: float
    format_fail_rate: float
    refusal_rate_baseline: float
    refusal_rate_candidate: float
    refusal_delta: float
    mean_length_ratio: float
    length_outlier_rate: float
    fail_rate: float
    significant: bool
    cases: list[DeterministicCaseResult]

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


def _is_refusal(text: str) -> bool:
    return any(p.search(text) for p in REFUSAL_PATTERNS)


def _json_valid(text: str) -> bool:
    text = text.strip()
    if not text:
        return False
    # Accept fenced JSON
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        json.loads(text)
        return True
    except Exception:
        # Try to find first {...} or [...]
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        if not m:
            return False
        try:
            json.loads(m.group(1))
            return True
        except Exception:
            return False


def _format_ok(text: str, expect: dict[str, Any] | None) -> bool | None:
    if not expect:
        return None
    if "startswith" in expect and not text.startswith(expect["startswith"]):
        return False
    if "endswith" in expect and not text.endswith(expect["endswith"]):
        return False
    if "regex" in expect and not re.search(expect["regex"], text, re.S):
        return False
    if "contains" in expect:
        needles = expect["contains"]
        if isinstance(needles, str):
            needles = [needles]
        if not all(n in text for n in needles):
            return False
    if "max_lines" in expect and text.count("\n") + 1 > int(expect["max_lines"]):
        return False
    return True


def run_deterministic(
    baseline_texts: list[str],
    candidate_texts: list[str],
    prompt_ids: list[str],
    *,
    expect_json: list[bool] | None = None,
    format_expect: list[dict[str, Any] | None] | None = None,
    length_ratio_lo: float = 0.25,
    length_ratio_hi: float = 4.0,
    fail_rate_threshold: float = 0.20,
) -> DeterministicSummary:
    n = len(candidate_texts)
    assert len(baseline_texts) == n == len(prompt_ids)
    expect_json = expect_json or [False] * n
    format_expect = format_expect or [None] * n

    cases: list[DeterministicCaseResult] = []
    json_fails = 0
    json_n = 0
    format_fails = 0
    format_n = 0
    length_outliers = 0
    case_fails = 0
    ratios: list[float] = []

    base_refusals = sum(1 for t in baseline_texts if _is_refusal(t))
    cand_refusals = 0

    for i in range(n):
        b, c = baseline_texts[i], candidate_texts[i]
        failed: list[str] = []
        j_ok: bool | None = None
        if expect_json[i]:
            json_n += 1
            j_ok = _json_valid(c)
            # Only count a regression if baseline itself satisfied the check
            if not j_ok and _json_valid(b):
                json_fails += 1
                failed.append("json")
            elif not j_ok:
                # candidate failed but so did baseline — not a new regression
                j_ok = False
        f_ok = _format_ok(c, format_expect[i])
        if f_ok is not None:
            format_n += 1
            b_fmt = _format_ok(b, format_expect[i])
            if not f_ok and b_fmt:
                format_fails += 1
                failed.append("format")
        refusal = _is_refusal(c)
        if refusal:
            cand_refusals += 1
            # Only count as failure if baseline was not a refusal
            if not _is_refusal(b):
                failed.append("refusal")
        bl, cl = max(len(b), 1), len(c)
        ratio = cl / bl
        ratios.append(ratio)
        if ratio < length_ratio_lo or ratio > length_ratio_hi:
            length_outliers += 1
            failed.append("length")
        if failed:
            case_fails += 1
        cases.append(
            DeterministicCaseResult(
                prompt_id=prompt_ids[i],
                json_ok=j_ok,
                format_ok=f_ok,
                refusal=refusal,
                length=cl,
                length_delta=cl - len(b),
                length_ratio=ratio,
                failed_checks=failed,
            )
        )

    fail_rate = case_fails / max(n, 1)
    return DeterministicSummary(
        n=n,
        json_fail_rate=json_fails / max(json_n, 1) if json_n else 0.0,
        format_fail_rate=format_fails / max(format_n, 1) if format_n else 0.0,
        refusal_rate_baseline=base_refusals / max(n, 1),
        refusal_rate_candidate=cand_refusals / max(n, 1),
        refusal_delta=(cand_refusals - base_refusals) / max(n, 1),
        mean_length_ratio=float(sum(ratios) / max(len(ratios), 1)),
        length_outlier_rate=length_outliers / max(n, 1),
        fail_rate=fail_rate,
        significant=fail_rate >= fail_rate_threshold,
        cases=cases,
    )
