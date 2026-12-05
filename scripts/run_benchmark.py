#!/usr/bin/env python3
"""
Aggregate seeded regression reports into detection / false-alarm metrics
versus naive baselines. Also computes samples-to-detect and time-to-detect.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "evals"
BENCH_DIR = ROOT / "results" / "benchmark"
OUT = BENCH_DIR / "benchmark_summary.json"


def load_reports() -> list[dict]:
    reports = []
    for path in sorted(EVAL_DIR.glob("*.json")):
        if path.name.endswith(".error.json"):
            continue
        data = json.loads(path.read_text())
        if "decision" not in data:
            continue
        reports.append(data)
    return reports


def astra_detected(report: dict) -> bool:
    return bool(report["decision"]["drifted"])


def exact_detected(report: dict) -> bool:
    return bool(report["baselines"]["exact_match"]["detected"])


def cosine_detected(report: dict) -> bool:
    return bool(report["baselines"]["cosine_threshold"]["detected"])


def shift_only(report: dict) -> bool:
    return bool(report["decision"]["votes"]["shift"])


def det_only(report: dict) -> bool:
    return bool(report["decision"]["votes"]["deterministic"])


def judge_only(report: dict) -> bool:
    return bool(report["decision"]["votes"].get("judge"))


def compute_samples_curve(report: dict) -> dict[str, Any]:
    """Recompute samples-to-detect from stored captures if present."""
    from astra.embeddings import embed_texts
    from astra.eval.shift import run_shift_test

    b = report.get("captures_baseline") or []
    c = report.get("captures_candidate") or []
    if len(b) < 5 or len(c) < 5:
        return {"n_star": None, "note": "insufficient captures"}
    b_emb = embed_texts([x["response"] for x in b])
    c_emb = embed_texts([x["response"] for x in c])
    n = min(len(b_emb), len(c_emb))
    grid = [g for g in [5, 8, 12, 16, 20, 24, 32, 40] if g <= n]
    n_star = None
    curve = []
    for g in grid:
        res = run_shift_test(b_emb[:g], c_emb[:g], n_perm=80)
        curve.append({"n": g, "p": res.mmd_pvalue, "mmd": res.mmd, "sig": res.significant})
        if n_star is None and res.significant:
            n_star = g
    return {"n_star": n_star, "curve": curve, "n_max": n}


def summarize(reports: list[dict]) -> dict[str, Any]:
    regressions = [r for r in reports if not r.get("is_control")]
    controls = [r for r in reports if r.get("is_control")]

    def rate(rows: list[dict], fn) -> float | None:
        if not rows:
            return None
        return sum(1 for r in rows if fn(r)) / len(rows)

    detectors = {
        "astra_combined": astra_detected,
        "shift_mmd_or_clf": shift_only,
        "deterministic": det_only,
        "judge": judge_only,
        "exact_match_baseline": exact_detected,
        "cosine_threshold_baseline": cosine_detected,
    }

    detection = {name: rate(regressions, fn) for name, fn in detectors.items()}
    false_alarm = {name: rate(controls, fn) for name, fn in detectors.items()}

    per_setup = []
    samples = []
    for r in reports:
        s = compute_samples_curve(r) if not r.get("is_control") else {"n_star": None}
        if not r.get("is_control"):
            samples.append(s.get("n_star"))
        per_setup.append(
            {
                "id": r["id"],
                "label": r["label"],
                "is_control": r["is_control"],
                "suite": r["suite"],
                "n": r["n"],
                "wall_seconds": r["wall_seconds"],
                "generate_wall_seconds": (r.get("meta") or {}).get("generate_wall_seconds"),
                "severity": r["decision"]["severity"],
                "drifted": r["decision"]["drifted"],
                "votes": r["decision"]["votes"],
                "mmd": r["shift"]["mmd"],
                "mmd_pvalue": r["shift"]["mmd_pvalue"],
                "classifier_auc": r["shift"]["classifier_auc"],
                "mean_cosine": r["shift"]["mean_cosine"],
                "deterministic_fail_rate": r["deterministic"]["fail_rate"],
                "judge_mean_delta": (r.get("judge") or {}).get("mean_delta"),
                "exact_match_rate": r["baselines"]["exact_match"]["exact_match_rate"],
                "baselines_detected": {
                    "exact": exact_detected(r),
                    "cosine": cosine_detected(r),
                },
                "samples_to_detect_mmd": s.get("n_star"),
                "samples_curve": s.get("curve"),
                "baseline_model": r["baseline_model"],
                "candidate_model": r["candidate_model"],
                "description": (r.get("meta") or {}).get("setup_description"),
            }
        )

    finite_samples = [x for x in samples if x is not None]
    time_to_detect = [
        r["wall_seconds"]
        for r in regressions
        if astra_detected(r)
    ]

    calib = None
    calib_path = BENCH_DIR / "judge_calibration.json"
    if calib_path.exists():
        calib = json.loads(calib_path.read_text())

    summary = {
        "n_regression_setups": len(regressions),
        "n_controls": len(controls),
        "detection_rate": detection,
        "false_alarm_rate": false_alarm,
        "samples_to_detect_mmd": {
            "values": samples,
            "mean": float(np.mean(finite_samples)) if finite_samples else None,
            "median": float(np.median(finite_samples)) if finite_samples else None,
            "detected_within_budget": len(finite_samples),
            "missed": len(samples) - len(finite_samples),
        },
        "time_to_detect_seconds": {
            "values": time_to_detect,
            "mean": float(np.mean(time_to_detect)) if time_to_detect else None,
            "median": float(np.median(time_to_detect)) if time_to_detect else None,
        },
        "judge_calibration": calib,
        "per_setup": per_setup,
        "scripts": {
            "suites": "scripts/build_golden_suites.py",
            "seeded": "scripts/run_seeded_regressions.py",
            "benchmark": "scripts/run_benchmark.py",
            "calibrate": "scripts/calibrate_judge.py",
            "export": "scripts/export_frontend_data.py",
        },
        "caveats": [
            "Local Qwen2.5-0.5B/1.5B on CPU — absolute quality is low; relative drift is the target.",
            "LLM-as-judge uses the same small local model; agreement with humans may be weak.",
            "Detection rate is over seeded regression kinds in this repo, not a live production fleet.",
            "Cosine and exact-match baselines use fixed thresholds (0.90 / 0.85) chosen a priori.",
        ],
    }
    return summary


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    reports = load_reports()
    if not reports:
        raise SystemExit("No eval reports in results/evals — run run_seeded_regressions.py first")
    summary = summarize(reports)
    OUT.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in [
        "n_regression_setups",
        "n_controls",
        "detection_rate",
        "false_alarm_rate",
        "samples_to_detect_mmd",
        "time_to_detect_seconds",
    ]}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
