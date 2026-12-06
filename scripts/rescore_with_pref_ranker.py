#!/usr/bin/env python3
"""Re-score seeded eval captures with the MiniLM preference ranker as judge."""

from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "evals"
OUT = ROOT / "results" / "benchmark" / "judge_benchmark_compare.json"
EVAL_JSON = ROOT / "results" / "benchmark" / "judge_eval.json"


def main() -> None:
    from astra.eval.combine import (
        baseline_cosine_threshold,
        baseline_exact_match,
        combine_signals,
    )
    from astra.eval.deterministic import DeterministicSummary
    from astra.eval.judge import JudgeCase, JudgeSummary
    from astra.eval.pref_ranker import PrefRanker
    from astra.eval.shift import ShiftResult

    ranker = PrefRanker()
    calib = None
    if EVAL_JSON.exists():
        raw = json.loads(EVAL_JSON.read_text())
        sel = raw.get("selected_model")
        calib = {
            "selected_model": sel,
            "agreement": (raw.get("models") or {}).get(sel, {}).get("agreement"),
            "bootstrap_95ci": (raw.get("models") or {}).get(sel, {}).get("bootstrap_95ci"),
            "n_test": raw.get("n_test"),
            "timestamp": raw.get("timestamp"),
        }

    before = {}
    before_path = ROOT / "results" / "benchmark" / "benchmark_summary.json"
    if before_path.exists():
        b = json.loads(before_path.read_text())
        before = {
            "detection_rate": b.get("detection_rate"),
            "false_alarm_rate": b.get("false_alarm_rate"),
            "judge_calibration": b.get("judge_calibration"),
        }

    reports = []
    t0 = time.perf_counter()
    for path in sorted(EVAL_DIR.glob("*.json")):
        if ".error." in path.name:
            continue
        r = json.loads(path.read_text())
        if not r.get("captures_baseline"):
            continue
        b_caps = r["captures_baseline"]
        c_caps = r["captures_candidate"]
        cases = []
        deltas = []
        n_reg = 0
        margin = 0.05
        for bc, cc in zip(b_caps, c_caps):
            # Identical texts → tie (avoids false alarms on T=0 controls)
            if (bc["response"] or "").strip() == (cc["response"] or "").strip():
                score_a = score_b = 0.5
                delta = 0.0
            else:
                d = ranker.decide(bc["question"], bc["response"], cc["response"])
                score_a, score_b = d.score_a, d.score_b
                if abs(score_a - score_b) < margin:
                    delta = 0.0
                elif d.winner == "a":
                    delta = -1.0
                    n_reg += 1
                else:
                    delta = 1.0
            deltas.append(delta)
            cases.append(
                JudgeCase(
                    prompt_id=bc["prompt_id"],
                    baseline_scores={"p_win": score_a},
                    candidate_scores={"p_win": score_b},
                    baseline_total=score_a,
                    candidate_total=score_b,
                    delta=delta,
                )
            )
        frac = n_reg / max(len(cases), 1)
        mean_delta = float(sum(deltas) / max(len(deltas), 1))
        jsum = JudgeSummary(
            n=len(cases),
            mean_baseline=float(sum(c.baseline_total for c in cases) / max(len(cases), 1)),
            mean_candidate=float(sum(c.candidate_total for c in cases) / max(len(cases), 1)),
            mean_delta=mean_delta,
            fraction_regressed=frac,
            significant=frac >= 0.25 or mean_delta <= -0.25,
            delta_threshold=-0.25,
            cases=cases,
            calibration=calib,
        )
        shift = ShiftResult(**{k: r["shift"][k] for k in ShiftResult.__dataclass_fields__})
        det = DeterministicSummary(
            **{
                k: r["deterministic"][k]
                for k in DeterministicSummary.__dataclass_fields__
                if k != "cases"
            },
            cases=[],
        )
        decision = combine_signals(shift, jsum, det)
        r["judge"] = jsum.to_dict()
        r["decision"] = decision.to_dict()
        r["baselines"] = {
            "exact_match": baseline_exact_match(
                [x["response"] for x in b_caps], [x["response"] for x in c_caps]
            ),
            "cosine_threshold": baseline_cosine_threshold(shift.mean_cosine),
        }
        r["meta"] = {
            **(r.get("meta") or {}),
            "judge_backend": ranker.name,
            "judge_protocol": "pref_ranker_minilm_logreg",
        }
        path.write_text(json.dumps(r, indent=2))
        reports.append(r)
        print(f"{r['id']}: sev={decision.severity} judge_vote={decision.votes['judge']} frac={frac:.2f}")

    regs = [x for x in reports if not x.get("is_control")]
    ctrls = [x for x in reports if x.get("is_control")]

    def rate(rows, pred):
        return (sum(1 for x in rows if pred(x)) / len(rows)) if rows else None

    after = {
        "n_regression_setups": len(regs),
        "n_controls": len(ctrls),
        "detection_rate": {
            "astra_combined": rate(regs, lambda x: x["decision"]["drifted"]),
            "judge": rate(regs, lambda x: x["decision"]["votes"].get("judge")),
            "shift_mmd_or_clf": rate(regs, lambda x: x["decision"]["votes"].get("shift")),
            "deterministic": rate(
                regs, lambda x: x["decision"]["votes"].get("deterministic")
            ),
            "exact_match_baseline": rate(
                regs, lambda x: x["baselines"]["exact_match"]["detected"]
            ),
            "cosine_threshold_baseline": rate(
                regs, lambda x: x["baselines"]["cosine_threshold"]["detected"]
            ),
        },
        "false_alarm_rate": {
            "astra_combined": rate(ctrls, lambda x: x["decision"]["drifted"]),
            "judge": rate(ctrls, lambda x: x["decision"]["votes"].get("judge")),
            "shift_mmd_or_clf": rate(
                ctrls, lambda x: x["decision"]["votes"].get("shift")
            ),
            "deterministic": rate(
                ctrls, lambda x: x["decision"]["votes"].get("deterministic")
            ),
            "exact_match_baseline": rate(
                ctrls, lambda x: x["baselines"]["exact_match"]["detected"]
            ),
            "cosine_threshold_baseline": rate(
                ctrls, lambda x: x["baselines"]["cosine_threshold"]["detected"]
            ),
        },
        "per_setup": [
            {
                "id": x["id"],
                "is_control": x["is_control"],
                "severity": x["decision"]["severity"],
                "drifted": x["decision"]["drifted"],
                "votes": x["decision"]["votes"],
                "judge_frac_regressed": x["judge"]["fraction_regressed"],
            }
            for x in reports
        ],
        "wall_seconds": time.perf_counter() - t0,
    }

    compare = {
        "script": "scripts/rescore_with_pref_ranker.py",
        "judge": ranker.name,
        "before": before,
        "after_pref_ranker": after,
        # Alias for frontend expecting after_ft_pairwise key
        "after_ft_pairwise": after,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OUT.write_text(json.dumps(compare, indent=2))

    # Refresh benchmark_summary with new judge rates while preserving other fields
    if before_path.exists():
        summary = json.loads(before_path.read_text())
        summary["detection_rate"] = after["detection_rate"]
        summary["false_alarm_rate"] = after["false_alarm_rate"]
        summary["judge_calibration"] = calib
        summary["judge_backend"] = ranker.name
        summary["updated_by"] = "scripts/rescore_with_pref_ranker.py"
        before_path.write_text(json.dumps(summary, indent=2))

    print(json.dumps({"before": before, "after": {
        "detection_rate": after["detection_rate"],
        "false_alarm_rate": after["false_alarm_rate"],
    }}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
