#!/usr/bin/env python3
"""
Evaluate base vs fine-tuned pairwise judges on held-out MT-Bench.

Writes results/benchmark/judge_eval.json with agreement + bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "judge"
OUT = ROOT / "results" / "benchmark" / "judge_eval.json"
ADAPTER = ROOT / "astra" / "assets" / "judge_lora"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def bootstrap_ci(correct_flags: list[bool], n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    arr = np.asarray(correct_flags, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None}
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means.append(float(arr[idx].mean()))
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {"mean": float(arr.mean()), "lo": lo, "hi": hi, "n_boot": n_boot}


def run_one(kind: str, pairs: list[dict]) -> dict:
    from astra.eval.pairwise_judge import PairwiseJudge

    adapter = ADAPTER if kind == "ft" else None
    if kind == "ft" and (adapter is None or not adapter.exists()):
        raise FileNotFoundError(f"Missing adapter at {ADAPTER}; run train_judge.py first")
    judge = PairwiseJudge(adapter_path=adapter)
    t0 = time.perf_counter()
    result = judge.agreement(pairs)
    wall = time.perf_counter() - t0
    flags = [d["correct"] for d in result["details"]]
    ci = bootstrap_ci(flags)
    return {
        "kind": kind,
        "judge_model": result["judge_model"],
        "method": result["method"],
        "n_scored": result["n_scored"],
        "agreement": result["agreement"],
        "correct": result["correct"],
        "bootstrap_95ci": ci,
        "wall_seconds": wall,
        "details": result["details"],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, default=DATA / "test.jsonl")
    parser.add_argument("--also-original24", action="store_true", default=True)
    parser.add_argument("--skip-ft", action="store_true")
    parser.add_argument("--skip-base", action="store_true")
    args = parser.parse_args()

    if not args.test.exists():
        from scripts.build_judge_dataset import main as build

        build()

    pairs = read_jsonl(args.test)
    print(f"test pairs: {len(pairs)}")

    out = {
        "test_file": str(args.test.relative_to(ROOT)),
        "n_test": len(pairs),
        "protocol": "pairwise logprob A vs B (identical for base and FT)",
        "script": "scripts/eval_judge.py",
    }

    if not args.skip_base:
        print("Evaluating base judge…")
        out["base"] = run_one("base", pairs)
        print(
            f"  base agreement={out['base']['agreement']:.3f} "
            f"CI=[{out['base']['bootstrap_95ci']['lo']:.3f}, "
            f"{out['base']['bootstrap_95ci']['hi']:.3f}]"
        )

    if not args.skip_ft:
        print("Evaluating fine-tuned judge…")
        out["finetuned"] = run_one("ft", pairs)
        print(
            f"  ft agreement={out['finetuned']['agreement']:.3f} "
            f"CI=[{out['finetuned']['bootstrap_95ci']['lo']:.3f}, "
            f"{out['finetuned']['bootstrap_95ci']['hi']:.3f}]"
        )

    if out.get("base") and out.get("finetuned"):
        out["delta_agreement"] = out["finetuned"]["agreement"] - out["base"]["agreement"]
        out["ft_beats_base"] = out["delta_agreement"] > 0

    # Continuity with the original 24-pair rubric number
    o24_path = DATA / "test_original24.jsonl"
    if args.also_original24 and o24_path.exists():
        o24 = read_jsonl(o24_path)
        section = {"n": len(o24)}
        if not args.skip_base:
            section["base"] = {
                k: v
                for k, v in run_one("base", o24).items()
                if k != "details"
            }
        if not args.skip_ft and ADAPTER.exists():
            section["finetuned"] = {
                k: v
                for k, v in run_one("ft", o24).items()
                if k != "details"
            }
        out["original24_pairwise"] = section

    # Drop bulky details from top-level for the committed summary? Keep them —
    # useful for analysis; strip for frontend export later.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    summary = {k: v for k, v in out.items() if k not in {"base", "finetuned"}}
    if "base" in out:
        summary["base"] = {k: out["base"][k] for k in out["base"] if k != "details"}
    if "finetuned" in out:
        summary["finetuned"] = {
            k: out["finetuned"][k] for k in out["finetuned"] if k != "details"
        }
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
