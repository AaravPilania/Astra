#!/usr/bin/env python3
"""
Measure per-pair judge latency and end-to-end drift-check latency.

Two independent runs on the same hardware; report p50/p95.

Writes results/benchmark/latency.json
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "judge"
EVALS = ROOT / "results" / "evals"
OUT = ROOT / "results" / "benchmark" / "latency.json"
ADAPTER = ROOT / "astra" / "assets" / "judge_lora"


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in path.open() if l.strip()]
    return rows if limit is None else rows[:limit]


def pct(xs: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=np.float64), p))


def hardware() -> dict:
    import torch

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": __import__("os").cpu_count(),
    }


def per_pair_times(decide_fn, pairs: list[dict]) -> list[float]:
    # warmup
    if pairs:
        decide_fn(pairs[0]["question"], pairs[0]["answer_a"], pairs[0]["answer_b"])
    times = []
    for r in pairs:
        t0 = time.perf_counter()
        decide_fn(r["question"], r["answer_a"], r["answer_b"])
        times.append(time.perf_counter() - t0)
    return times


def e2e_drift_once(report_path: Path, judge_decide) -> dict:
    """Re-judge all pairs in a committed capture report; time wall only for judge loop."""
    report = json.loads(report_path.read_text())
    base = report["captures_baseline"]
    cand = report["captures_candidate"]
    n = min(len(base), len(cand))
    times = []
    t_all = time.perf_counter()
    for i in range(n):
        q = base[i].get("prompt") or base[i].get("input") or ""
        a = base[i]["response"]
        b = cand[i]["response"]
        t0 = time.perf_counter()
        judge_decide(q, a, b)
        times.append(time.perf_counter() - t0)
    wall = time.perf_counter() - t_all
    return {
        "setup_id": report["id"],
        "n_pairs": n,
        "wall_seconds": wall,
        "per_pair_seconds": times,
        "p50": pct(times, 50),
        "p95": pct(times, 95),
    }


def summarize_runs(run_lists: list[list[float]]) -> dict:
    # pool all observed pair times across runs for overall p50/p95; also per-run
    pooled = [t for run in run_lists for t in run]
    return {
        "n_runs": len(run_lists),
        "n_pairs_per_run": [len(r) for r in run_lists],
        "per_run": [
            {"p50": pct(r, 50), "p95": pct(r, 95), "mean": float(np.mean(r))}
            for r in run_lists
        ],
        "pooled_p50": pct(pooled, 50),
        "pooled_p95": pct(pooled, 95),
        "pooled_mean": float(np.mean(pooled)),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-pairs", type=int, default=64)
    parser.add_argument("--which", choices=["pref", "lora", "base", "auto"], default="auto")
    parser.add_argument("--e2e-setup", default="qa_model_swap")
    args = parser.parse_args()

    pairs = read_jsonl(DATA / "test.jsonl", limit=args.n_pairs)
    hw = hardware()

    which = args.which
    if which == "auto":
        # Prefer whatever judge_eval selected, else pref
        je = ROOT / "results" / "benchmark" / "judge_eval.json"
        if je.exists():
            which = {
                "pref_ranker_minilm_logreg": "pref",
                "lora_qwen05b_pairwise": "lora",
                "base_pairwise_logprob": "base",
            }.get(json.loads(je.read_text()).get("selected_model", ""), "pref")
        else:
            which = "pref"

    if which == "pref":
        from astra.eval.pref_ranker import PrefRanker

        judge = PrefRanker()
        decide = judge.decide
        label = judge.name
    elif which == "lora":
        from astra.eval.pairwise_judge import PairwiseJudge

        judge = PairwiseJudge(adapter_path=ADAPTER)
        decide = lambda q, a, b: judge.decide(q, a, b)  # noqa: E731
        label = judge.name
    else:
        from astra.eval.pairwise_judge import PairwiseJudge

        judge = PairwiseJudge(adapter_path=None)
        decide = lambda q, a, b: judge.decide(q, a, b)  # noqa: E731
        label = judge.name

    # unwrap RankDecision / PairwiseDecision
    def decide_fn(q, a, b):
        return decide(q, a, b)

    print(f"measuring {label} on {len(pairs)} pairs × 2 runs", flush=True)
    run_times = []
    for run in (1, 2):
        ts = per_pair_times(decide_fn, pairs)
        run_times.append(ts)
        print(
            f"  run {run}: p50={pct(ts,50)*1000:.1f}ms p95={pct(ts,95)*1000:.1f}ms",
            flush=True,
        )

    e2e_path = EVALS / f"{args.e2e_setup}.json"
    e2e_runs = []
    if e2e_path.exists():
        for run in (1, 2):
            e2e = e2e_drift_once(e2e_path, decide_fn)
            e2e_runs.append(e2e)
            print(
                f"  e2e run {run} {args.e2e_setup}: wall={e2e['wall_seconds']:.2f}s "
                f"p50={e2e['p50']*1000:.1f}ms p95={e2e['p95']*1000:.1f}ms",
                flush=True,
            )

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "judge": label,
        "which": which,
        "per_pair": {
            "n_pairs": len(pairs),
            "source": "data/judge/test.jsonl prefix",
            **summarize_runs(run_times),
            "units": "seconds",
        },
        "e2e_drift_check": {
            "setup": args.e2e_setup,
            "definition": (
                "Wall time to re-score all baseline/candidate pairs in the committed "
                f"capture {args.e2e_setup}.json with the shipped judge (judge loop only; "
                "excludes regeneration and embedding shift)."
            ),
            "runs": [
                {
                    "run": i + 1,
                    "wall_seconds": r["wall_seconds"],
                    "n_pairs": r["n_pairs"],
                    "per_pair_p50": r["p50"],
                    "per_pair_p95": r["p95"],
                }
                for i, r in enumerate(e2e_runs)
            ],
            "wall_p50": pct([r["wall_seconds"] for r in e2e_runs], 50) if e2e_runs else None,
            "wall_p95": pct([r["wall_seconds"] for r in e2e_runs], 95) if e2e_runs else None,
        },
        "script": "scripts/measure_latency.py",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)[:2000])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
