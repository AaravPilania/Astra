#!/usr/bin/env python3
"""
Re-run shift (+ combine) on committed eval captures after detector improvements.
Does not regenerate LLM outputs — only recomputes statistics.
"""

from __future__ import annotations

import json
from pathlib import Path

from astra.embeddings import embed_texts
from astra.eval.combine import (
    baseline_cosine_threshold,
    baseline_exact_match,
    combine_signals,
)
from astra.eval.deterministic import DeterministicSummary
from astra.eval.judge import JudgeSummary
from astra.eval.shift import run_shift_test

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "evals"


def main() -> None:
    for path in sorted(EVAL_DIR.glob("*.json")):
        if ".error." in path.name:
            continue
        report = json.loads(path.read_text())
        b = report.get("captures_baseline") or []
        c = report.get("captures_candidate") or []
        if len(b) < 3:
            print(f"skip {path.name}: no captures")
            continue
        b_emb = embed_texts([x["response"] for x in b])
        c_emb = embed_texts([x["response"] for x in c])
        shift = run_shift_test(b_emb, c_emb, n_perm=150)
        report["shift"] = shift.to_dict()

        # Rebuild dataclasses for combine
        det = DeterministicSummary(
            **{
                k: report["deterministic"][k]
                for k in DeterministicSummary.__dataclass_fields__
                if k != "cases"
            },
            cases=[],
        )
        judge = None
        if report.get("judge"):
            j = report["judge"]
            judge = JudgeSummary(
                n=j["n"],
                mean_baseline=j["mean_baseline"],
                mean_candidate=j["mean_candidate"],
                mean_delta=j["mean_delta"],
                fraction_regressed=j["fraction_regressed"],
                significant=j["significant"],
                delta_threshold=j.get("delta_threshold", -0.4),
                cases=[],
                calibration=j.get("calibration"),
            )
        decision = combine_signals(shift, judge, det)
        report["decision"] = decision.to_dict()
        report["baselines"] = {
            "exact_match": baseline_exact_match(
                [x["response"] for x in b], [x["response"] for x in c]
            ),
            "cosine_threshold": baseline_cosine_threshold(shift.mean_cosine),
        }
        path.write_text(json.dumps(report, indent=2))
        print(
            f"{report['id']}: severity={decision.severity} "
            f"shift={decision.votes['shift']} "
            f"cos={shift.mean_cosine:.3f} paired_p={shift.paired_cosine_pvalue:.3f} "
            f"mmd_p={shift.mmd_pvalue:.3f}"
        )


if __name__ == "__main__":
    main()
