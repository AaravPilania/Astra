#!/usr/bin/env python3
"""Copy committed eval/benchmark JSON into frontend/public/data. No hand-typed numbers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "evals"
BENCH_DIR = ROOT / "results" / "benchmark"
OUT = ROOT / "frontend" / "public" / "data"


def project_point(emb, seed: int = 0):
    """Deterministic 2D projection via PCA on the fly (numpy SVD)."""
    import numpy as np

    x = np.asarray(emb, dtype=np.float64)
    if len(x) < 2:
        return [[0.0, 0.0] for _ in x]
    x = x - x.mean(axis=0, keepdims=True)
    # thin SVD
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    pts = x @ vt[:2].T
    # normalise to [-1,1]
    m = np.max(np.abs(pts)) + 1e-8
    pts = pts / m
    return pts.tolist()


def slim_report(report: dict) -> dict:
    """UI payload: metrics + drift plate + worst diffs; drop bulky raw captures optionally keep short."""
    from astra.embeddings import embed_texts

    b = report.get("captures_baseline") or []
    c = report.get("captures_candidate") or []
    plate = {"baseline": [], "candidate": []}
    if b and c:
        b_emb = embed_texts([x["response"] for x in b])
        c_emb = embed_texts([x["response"] for x in c])
        # Joint PCA
        import numpy as np

        joint = np.vstack([b_emb, c_emb])
        pts = project_point(joint)
        n = len(b)
        plate = {
            "baseline": [
                {"x": pts[i][0], "y": pts[i][1], "id": b[i]["prompt_id"]}
                for i in range(n)
            ],
            "candidate": [
                {"x": pts[n + i][0], "y": pts[n + i][1], "id": c[i]["prompt_id"]}
                for i in range(n)
            ],
        }

    return {
        "id": report["id"],
        "suite": report["suite"],
        "label": report["label"],
        "is_control": report["is_control"],
        "n": report["n"],
        "wall_seconds": report["wall_seconds"],
        "baseline_model": report["baseline_model"],
        "candidate_model": report["candidate_model"],
        "shift": report["shift"],
        "judge": {
            k: report["judge"][k]
            for k in [
                "n",
                "mean_baseline",
                "mean_candidate",
                "mean_delta",
                "fraction_regressed",
                "significant",
                "calibration",
            ]
        }
        if report.get("judge")
        else None,
        "deterministic": {
            k: report["deterministic"][k]
            for k in [
                "n",
                "json_fail_rate",
                "format_fail_rate",
                "refusal_rate_baseline",
                "refusal_rate_candidate",
                "refusal_delta",
                "mean_length_ratio",
                "length_outlier_rate",
                "fail_rate",
                "significant",
            ]
        },
        "decision": report["decision"],
        "baselines": report["baselines"],
        "slices": report["slices"],
        "worst_diffs": report.get("worst_diffs") or [],
        "drift_plate": plate,
        "meta": {
            "setup_description": (report.get("meta") or {}).get("setup_description"),
            "generate_wall_seconds": (report.get("meta") or {}).get("generate_wall_seconds"),
            "break_retrieval": (report.get("meta") or {}).get("break_retrieval"),
            "baseline_temperature": (report.get("meta") or {}).get("baseline_temperature"),
            "candidate_temperature": (report.get("meta") or {}).get("candidate_temperature"),
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # clear old json
    for p in OUT.glob("*.json"):
        p.unlink()

    index = []
    for path in sorted(EVAL_DIR.glob("*.json")):
        if ".error." in path.name:
            continue
        report = json.loads(path.read_text())
        if "decision" not in report:
            continue
        slim = slim_report(report)
        (OUT / f"{slim['id']}.json").write_text(json.dumps(slim, indent=2))
        index.append(
            {
                "id": slim["id"],
                "suite": slim["suite"],
                "label": slim["label"],
                "is_control": slim["is_control"],
                "severity": slim["decision"]["severity"],
                "drifted": slim["decision"]["drifted"],
                "n": slim["n"],
                "mmd_pvalue": slim["shift"]["mmd_pvalue"],
                "mean_cosine": slim["shift"]["mean_cosine"],
                "baseline_model": slim["baseline_model"],
                "candidate_model": slim["candidate_model"],
                "description": slim["meta"].get("setup_description"),
            }
        )
        print(f"exported {slim['id']}")

    summary_src = BENCH_DIR / "benchmark_summary.json"
    if summary_src.exists():
        shutil.copy(summary_src, OUT / "benchmark_summary.json")
    calib = BENCH_DIR / "judge_calibration.json"
    if calib.exists():
        shutil.copy(calib, OUT / "judge_calibration.json")

    # Judge training / eval artifacts (strip bulky per-pair details for the UI)
    train_src = BENCH_DIR / "judge_train.json"
    if train_src.exists():
        shutil.copy(train_src, OUT / "judge_train.json")
    eval_src = BENCH_DIR / "judge_eval.json"
    if eval_src.exists():
        raw = json.loads(eval_src.read_text())
        slim_eval = {k: v for k, v in raw.items() if k not in {"base", "finetuned", "models"}}
        for key in ("base", "finetuned"):
            if key in raw:
                slim_eval[key] = {
                    kk: vv for kk, vv in raw[key].items() if kk != "details"
                }
        if "models" in raw:
            slim_eval["models"] = {
                name: {kk: vv for kk, vv in blob.items() if kk != "details"}
                for name, blob in raw["models"].items()
            }
        (OUT / "judge_eval.json").write_text(json.dumps(slim_eval, indent=2))
    # Also copy timestamped judge eval if present (stable name already above)
    for stamped in sorted(BENCH_DIR.glob("judge_eval_*.json")):
        shutil.copy(stamped, OUT / stamped.name)
    compare_src = BENCH_DIR / "judge_benchmark_compare.json"
    if compare_src.exists():
        shutil.copy(compare_src, OUT / "judge_benchmark_compare.json")

    (OUT / "index.json").write_text(
        json.dumps(
            {
                "evals": index,
                "n": len(index),
                "generated_by": "scripts/export_frontend_data.py",
            },
            indent=2,
        )
    )
    print(f"index n={len(index)} → {OUT}")


if __name__ == "__main__":
    main()
