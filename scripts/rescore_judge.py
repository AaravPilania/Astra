#!/usr/bin/env python3
"""
Re-score committed eval captures with base and/or fine-tuned pairwise judges.
Does not regenerate model outputs. Updates judge + decision fields and writes
results/benchmark/judge_benchmark_compare.json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "evals"
OUT = ROOT / "results" / "benchmark" / "judge_benchmark_compare.json"
ADAPTER = ROOT / "astra" / "assets" / "judge_lora"
CALIB = ROOT / "results" / "benchmark" / "judge_eval.json"


def load_eval(path: Path) -> dict:
    return json.loads(path.read_text())


def rescore_one(report: dict, judge, calibration: dict | None) -> dict:
    from astra.eval.combine import (
        baseline_cosine_threshold,
        baseline_exact_match,
        combine_signals,
    )
    from astra.eval.deterministic import DeterministicSummary
    from astra.eval.judge import JudgeSummary
    from astra.eval.pairwise_judge import run_pairwise_regression_judge
    from astra.eval.shift import ShiftResult

    b = report["captures_baseline"]
    c = report["captures_candidate"]
    ids = [x["prompt_id"] for x in b]
    questions = [x["question"] for x in b]
    judge_dict = run_pairwise_regression_judge(
        judge,
        prompt_ids=ids,
        questions=questions,
        baseline_answers=[x["response"] for x in b],
        candidate_answers=[x["response"] for x in c],
        calibration=calibration,
    )
    shift = ShiftResult(**{k: report["shift"][k] for k in ShiftResult.__dataclass_fields__})
    det = DeterministicSummary(
        **{
            k: report["deterministic"][k]
            for k in DeterministicSummary.__dataclass_fields__
            if k != "cases"
        },
        cases=[],
    )
    jsum = JudgeSummary(
        n=judge_dict["n"],
        mean_baseline=judge_dict["mean_baseline"],
        mean_candidate=judge_dict["mean_candidate"],
        mean_delta=judge_dict["mean_delta"],
        fraction_regressed=judge_dict["fraction_regressed"],
        significant=judge_dict["significant"],
        delta_threshold=judge_dict["delta_threshold"],
        cases=[],
        calibration=calibration,
    )
    decision = combine_signals(shift, jsum, det)
    report = dict(report)
    report["judge"] = judge_dict
    report["decision"] = decision.to_dict()
    report["baselines"] = {
        "exact_match": baseline_exact_match(
            [x["response"] for x in b], [x["response"] for x in c]
        ),
        "cosine_threshold": baseline_cosine_threshold(shift.mean_cosine),
    }
    report["meta"] = {
        **(report.get("meta") or {}),
        "judge_backend": getattr(judge, "name", "unknown"),
        "judge_protocol": "pairwise_logprob",
    }
    return report


def summarize(reports: list[dict]) -> dict:
    regs = [r for r in reports if not r.get("is_control")]
    ctrls = [r for r in reports if r.get("is_control")]

    def rate(rows, pred):
        if not rows:
            return None
        return sum(1 for r in rows if pred(r)) / len(rows)

    return {
        "n_regression_setups": len(regs),
        "n_controls": len(ctrls),
        "detection_rate": {
            "astra_combined": rate(regs, lambda r: r["decision"]["drifted"]),
            "judge": rate(regs, lambda r: r["decision"]["votes"].get("judge")),
            "shift_mmd_or_clf": rate(regs, lambda r: r["decision"]["votes"].get("shift")),
            "deterministic": rate(
                regs, lambda r: r["decision"]["votes"].get("deterministic")
            ),
            "exact_match_baseline": rate(
                regs, lambda r: r["baselines"]["exact_match"]["detected"]
            ),
            "cosine_threshold_baseline": rate(
                regs, lambda r: r["baselines"]["cosine_threshold"]["detected"]
            ),
        },
        "false_alarm_rate": {
            "astra_combined": rate(ctrls, lambda r: r["decision"]["drifted"]),
            "judge": rate(ctrls, lambda r: r["decision"]["votes"].get("judge")),
            "shift_mmd_or_clf": rate(
                ctrls, lambda r: r["decision"]["votes"].get("shift")
            ),
            "deterministic": rate(
                ctrls, lambda r: r["decision"]["votes"].get("deterministic")
            ),
            "exact_match_baseline": rate(
                ctrls, lambda r: r["baselines"]["exact_match"]["detected"]
            ),
            "cosine_threshold_baseline": rate(
                ctrls, lambda r: r["baselines"]["cosine_threshold"]["detected"]
            ),
        },
        "per_setup": [
            {
                "id": r["id"],
                "is_control": r["is_control"],
                "severity": r["decision"]["severity"],
                "drifted": r["decision"]["drifted"],
                "votes": r["decision"]["votes"],
                "judge_frac_regressed": r["judge"]["fraction_regressed"],
                "judge_mean_delta": r["judge"]["mean_delta"],
            }
            for r in reports
        ],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["base", "ft", "both"], default="both")
    parser.add_argument(
        "--write-evals",
        choices=["none", "ft", "base"],
        default="ft",
        help="Which judge scores to write back into results/evals/*.json",
    )
    args = parser.parse_args()

    from astra.eval.pairwise_judge import PairwiseJudge

    reports = []
    for path in sorted(EVAL_DIR.glob("*.json")):
        if ".error." in path.name:
            continue
        r = load_eval(path)
        if not r.get("captures_baseline"):
            continue
        reports.append((path, r))

    calib = None
    if CALIB.exists():
        raw = json.loads(CALIB.read_text())
        # Prefer FT calibration block for FT runs
        calib = {
            "base": {k: raw["base"][k] for k in raw.get("base", {}) if k != "details"}
            if "base" in raw
            else None,
            "finetuned": {
                k: raw["finetuned"][k]
                for k in raw.get("finetuned", {})
                if k != "details"
            }
            if "finetuned" in raw
            else None,
        }

    compare = {
        "script": "scripts/rescore_judge.py",
        "n_evals": len(reports),
        "before_note": "Previous rubric-judge rates from results/benchmark/benchmark_summary.json",
    }
    before_path = ROOT / "results" / "benchmark" / "benchmark_summary.json"
    if before_path.exists():
        before = json.loads(before_path.read_text())
        compare["before"] = {
            "detection_rate": before.get("detection_rate"),
            "false_alarm_rate": before.get("false_alarm_rate"),
            "judge_calibration": before.get("judge_calibration"),
        }

    if args.which in {"base", "both"}:
        print("Rescoring with BASE pairwise judge…")
        base_judge = PairwiseJudge(adapter_path=None)
        base_reports = [
            rescore_one(r, base_judge, (calib or {}).get("base")) for _, r in reports
        ]
        compare["after_base_pairwise"] = summarize(base_reports)
        if args.write_evals == "base":
            for (path, _), new_r in zip(reports, base_reports):
                path.write_text(json.dumps(new_r, indent=2))
                print(f"  wrote {path.name}")

    if args.which in {"ft", "both"}:
        if not ADAPTER.exists():
            raise SystemExit(f"Adapter missing: {ADAPTER}")
        print("Rescoring with FINE-TUNED pairwise judge…")
        ft_judge = PairwiseJudge(adapter_path=ADAPTER)
        ft_reports = [
            rescore_one(r, ft_judge, (calib or {}).get("finetuned"))
            for _, r in reports
        ]
        compare["after_ft_pairwise"] = summarize(ft_reports)
        if args.write_evals == "ft":
            for (path, _), new_r in zip(reports, ft_reports):
                path.write_text(json.dumps(new_r, indent=2))
                print(f"  wrote {path.name}")

    OUT.write_text(json.dumps(compare, indent=2))
    print(json.dumps({k: v for k, v in compare.items() if k != "before"}, indent=2)[:2000])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
