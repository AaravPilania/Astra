#!/usr/bin/env python3
"""
Held-out MT-Bench evaluation: base pairwise logprob vs MiniLM pref ranker.

Writes timestamped results/benchmark/judge_eval_<UTC>.json and stable judge_eval.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "judge"
OUT_DIR = ROOT / "results" / "benchmark"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def bootstrap_ci(flags: list[bool], n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    arr = np.asarray(flags, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n_boot": n_boot}
    means = [float(arr[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    means.sort()
    return {
        "mean": float(arr.mean()),
        "lo": means[int(0.025 * n_boot)],
        "hi": means[int(0.975 * n_boot)],
        "n_boot": n_boot,
    }


def main() -> None:
    from astra.eval.pairwise_judge import PairwiseJudge
    from astra.eval.pref_ranker import PrefRanker

    pairs = read_jsonl(DATA / "test.jsonl")
    results = {}

    pr = PrefRanker()
    t0 = time.perf_counter()
    r = pr.agreement(pairs)
    results["pref_ranker_minilm_logreg"] = {
        "agreement": r["agreement"],
        "correct": r["correct"],
        "n_scored": r["n_scored"],
        "bootstrap_95ci": bootstrap_ci([d["correct"] for d in r["details"]]),
        "wall_seconds": time.perf_counter() - t0,
        "judge_model": r["judge_model"],
        "method": r["method"],
    }

    base = PairwiseJudge(adapter_path=None)
    t0 = time.perf_counter()
    r2 = base.agreement(pairs)
    results["base_pairwise_logprob"] = {
        "agreement": r2["agreement"],
        "correct": r2["correct"],
        "n_scored": r2["n_scored"],
        "bootstrap_95ci": bootstrap_ci([d["correct"] for d in r2["details"]]),
        "wall_seconds": time.perf_counter() - t0,
        "judge_model": r2["judge_model"],
        "method": r2["method"],
    }

    best = max(results, key=lambda k: results[k]["agreement"] or 0)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = {
        "timestamp": ts,
        "iso_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_test": len(pairs),
        "test_file": "data/judge/test.jsonl",
        "test_source": "lmsys/mt_bench_human_judgments turn=1 decisive (held out)",
        "train_sources": ["nvidia/HelpSteer2:train"],
        "protocol": "pairwise preference accuracy vs human winner; bootstrap 95% CI",
        "baseline": "base_pairwise_logprob",
        "selected_model": best,
        "selected_beats_baseline": best != "base_pairwise_logprob"
        and (results[best]["agreement"] or 0)
        > (results["base_pairwise_logprob"]["agreement"] or 0),
        "delta_vs_baseline": (results[best]["agreement"] or 0)
        - (results["base_pairwise_logprob"]["agreement"] or 0),
        "models": results,
        "lora_note": (
            "CPU LoRA on Qwen2.5-0.5B was mid-run (~step 160); best val_loss=0.6976 at "
            "step 100 then degraded. No checkpoint saved; killed under budget. "
            "See results/benchmark/judge_train.json."
        ),
        "script": "scripts/eval_pref_models.py",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamped = OUT_DIR / f"judge_eval_{ts}.json"
    stamped.write_text(json.dumps(out, indent=2))
    (OUT_DIR / "judge_eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in out if k != "models"}, indent=2))
    print("models:", {k: v["agreement"] for k, v in results.items()})
    print("wrote", stamped)


if __name__ == "__main__":
    main()
