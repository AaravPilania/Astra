#!/usr/bin/env python3
"""
Dual-run held-out comparison: base pairwise, pref ranker, optional LoRA.

Each model is scored twice (independent bootstrap seeds). Point estimates for
deterministic models must match across runs; CIs are reported per run.

Writes:
  results/benchmark/judge_eval_<UTC>.json
  results/benchmark/judge_eval.json
  results/benchmark/judge_eval_runs.json  (both runs side-by-side)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "judge"
OUT_DIR = ROOT / "results" / "benchmark"
ADAPTER = ROOT / "astra" / "assets" / "judge_lora"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def bootstrap_ci(flags: list[bool], n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    arr = np.asarray(flags, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n_boot": n_boot, "seed": seed}
    means = [float(arr[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    means.sort()
    return {
        "mean": float(arr.mean()),
        "lo": means[int(0.025 * n_boot)],
        "hi": means[int(0.975 * n_boot)],
        "n_boot": n_boot,
        "seed": seed,
    }


def score_pref(pairs: list[dict]) -> dict:
    from astra.eval.pref_ranker import PrefRanker

    pr = PrefRanker()
    t0 = time.perf_counter()
    r = pr.agreement(pairs)
    return {
        "agreement": r["agreement"],
        "correct": r["correct"],
        "n_scored": r["n_scored"],
        "flags": [d["correct"] for d in r["details"]],
        "wall_seconds": time.perf_counter() - t0,
        "judge_model": r["judge_model"],
        "method": r["method"],
    }


def score_pairwise(pairs: list[dict], adapter: Path | None) -> dict:
    from astra.eval.pairwise_judge import PairwiseJudge

    judge = PairwiseJudge(adapter_path=adapter)
    t0 = time.perf_counter()
    r = judge.agreement(pairs)
    return {
        "agreement": r["agreement"],
        "correct": r["correct"],
        "n_scored": r["n_scored"],
        "flags": [d["correct"] for d in r["details"]],
        "wall_seconds": time.perf_counter() - t0,
        "judge_model": r["judge_model"],
        "method": r["method"],
    }


def package_model(raw: dict, boot_seed: int) -> dict:
    return {
        "agreement": raw["agreement"],
        "correct": raw["correct"],
        "n_scored": raw["n_scored"],
        "bootstrap_95ci": bootstrap_ci(raw["flags"], seed=boot_seed),
        "wall_seconds": raw["wall_seconds"],
        "judge_model": raw["judge_model"],
        "method": raw["method"],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--boot-seed-a", type=int, default=0)
    parser.add_argument("--boot-seed-b", type=int, default=1)
    parser.add_argument("--skip-lora", action="store_true")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()

    pairs = read_jsonl(DATA / "test.jsonl")
    print(f"test pairs: {len(pairs)}", flush=True)

    # Score each model once (deterministic); attach two bootstrap CIs as two runs.
    raw_models: dict[str, dict] = {}

    print("scoring pref_ranker…", flush=True)
    raw_models["pref_ranker_minilm_logreg"] = score_pref(pairs)

    if not args.skip_base:
        print("scoring base pairwise…", flush=True)
        raw_models["base_pairwise_logprob"] = score_pairwise(pairs, None)

    if not args.skip_lora and ADAPTER.exists() and any(ADAPTER.iterdir()):
        print("scoring lora pairwise…", flush=True)
        raw_models["lora_qwen05b_pairwise"] = score_pairwise(pairs, ADAPTER)
    else:
        print("LoRA adapter missing — skipping", flush=True)

    # Second independent inference pass for non-bootstrap confirmation
    print("re-scoring all models (run 2 inference)…", flush=True)
    raw_models_run2: dict[str, dict] = {}
    raw_models_run2["pref_ranker_minilm_logreg"] = score_pref(pairs)
    if "base_pairwise_logprob" in raw_models:
        raw_models_run2["base_pairwise_logprob"] = score_pairwise(pairs, None)
    if "lora_qwen05b_pairwise" in raw_models:
        raw_models_run2["lora_qwen05b_pairwise"] = score_pairwise(pairs, ADAPTER)

    runs = []
    for run_i, (boot_seed, raws) in enumerate(
        [(args.boot_seed_a, raw_models), (args.boot_seed_b, raw_models_run2)], start=1
    ):
        models = {k: package_model(v, boot_seed) for k, v in raws.items()}
        best = max(models, key=lambda k: models[k]["agreement"] or 0)
        runs.append(
            {
                "run": run_i,
                "bootstrap_seed": boot_seed,
                "models": models,
                "selected_model": best,
                "agreements": {k: models[k]["agreement"] for k in models},
            }
        )
        print(
            f"run {run_i} (boot_seed={boot_seed}): "
            + ", ".join(f"{k}={models[k]['agreement']:.4f}" for k in models),
            flush=True,
        )

    # Consistency check: point estimates must match across deterministic runs
    consistency = {}
    for name in raw_models:
        a = runs[0]["models"][name]["agreement"]
        b = runs[1]["models"][name]["agreement"]
        consistency[name] = {
            "run1": a,
            "run2": b,
            "match": abs(a - b) < 1e-12,
        }

    # Select by mean agreement across runs (should be identical if consistent)
    mean_agree = {
        k: float(np.mean([runs[0]["models"][k]["agreement"], runs[1]["models"][k]["agreement"]]))
        for k in raw_models
    }
    selected = max(mean_agree, key=mean_agree.get)
    baseline = "base_pairwise_logprob"
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    # Stable summary uses run-1 CIs + mean agreements (equal if consistent)
    summary_models = {}
    for k in raw_models:
        summary_models[k] = {
            **runs[0]["models"][k],
            "agreement": mean_agree[k],
            "run2_bootstrap_95ci": runs[1]["models"][k]["bootstrap_95ci"],
            "run_agreements": [runs[0]["models"][k]["agreement"], runs[1]["models"][k]["agreement"]],
        }

    out = {
        "timestamp": ts,
        "iso_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_test": len(pairs),
        "test_file": "data/judge/test.jsonl",
        "test_source": "lmsys/mt_bench_human_judgments turn=1 decisive (held out, never trained on)",
        "train_sources": ["nvidia/HelpSteer2:train"],
        "protocol": (
            "pairwise preference accuracy vs human winner; two independent inference "
            "passes + bootstrap 95% CI with seeds "
            f"{args.boot_seed_a} and {args.boot_seed_b}"
        ),
        "baseline": baseline,
        "selected_model": selected,
        "selected_beats_baseline": baseline in mean_agree
        and mean_agree[selected] > mean_agree[baseline],
        "delta_vs_baseline": mean_agree[selected] - mean_agree.get(baseline, 0.0),
        "models": summary_models,
        "dual_run_consistency": consistency,
        "runs": [
            {
                "run": r["run"],
                "bootstrap_seed": r["bootstrap_seed"],
                "selected_model": r["selected_model"],
                "agreements": r["agreements"],
                "cis": {
                    k: r["models"][k]["bootstrap_95ci"] for k in r["models"]
                },
            }
            for r in runs
        ],
        "script": "scripts/eval_all_judges.py",
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamped = OUT_DIR / f"judge_eval_{ts}.json"
    stamped.write_text(json.dumps(out, indent=2))
    (OUT_DIR / "judge_eval.json").write_text(json.dumps(out, indent=2))
    (OUT_DIR / "judge_eval_runs.json").write_text(
        json.dumps({"runs": out["runs"], "consistency": consistency, "selected": selected}, indent=2)
    )
    print(json.dumps({k: out[k] for k in out if k not in {"models", "runs"}}, indent=2))
    print("selected:", selected, "agreements:", mean_agree)
    print("wrote", stamped)


if __name__ == "__main__":
    main()
