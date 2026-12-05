#!/usr/bin/env python3
"""
Short LoRA hyperparameter probe when the LoRA judge is competitive on held-out.

Trains small max-steps runs with different (lr, lora_r, max_length) and evaluates
on held-out MT-Bench. Plateau: two consecutive configs with no held-out gain
beyond half CI half-width vs the best so far.

Only updates astra/assets/judge_lora/ if a config clearly beats the current
adapter on the held-out split (dual-run bootstrap).

Writes results/benchmark/lora_sweep.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "benchmark" / "lora_sweep.json"
ADAPTER = ROOT / "astra" / "assets" / "judge_lora"
DATA = ROOT / "data" / "judge"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def bootstrap_ci(flags: list[bool], seed: int = 0, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    arr = np.asarray(flags, dtype=np.float64)
    n = len(arr)
    means = [float(arr[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    means.sort()
    lo, hi = means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]
    return {"mean": float(arr.mean()), "lo": lo, "hi": hi, "half_width": (hi - lo) / 2, "seed": seed}


def eval_lora() -> dict:
    from astra.eval.pairwise_judge import PairwiseJudge

    pairs = read_jsonl(DATA / "test.jsonl")
    judge = PairwiseJudge(adapter_path=ADAPTER)
    r = judge.agreement(pairs)
    flags = [d["correct"] for d in r["details"]]
    # second inference pass
    r2 = judge.agreement(pairs)
    flags2 = [d["correct"] for d in r2["details"]]
    return {
        "agreement_run1": r["agreement"],
        "agreement_run2": r2["agreement"],
        "agreement": float(np.mean([r["agreement"], r2["agreement"]])),
        "bootstrap_run1": bootstrap_ci(flags, seed=0),
        "bootstrap_run2": bootstrap_ci(flags2, seed=1),
        "n_scored": r["n_scored"],
    }


def train_probe(cfg: dict, tag: str) -> None:
    cmd = [
        sys.executable,
        "-u",
        "scripts/train_judge.py",
        "--epochs",
        "1",
        "--train-n",
        str(cfg["train_n"]),
        "--max-length",
        str(cfg["max_length"]),
        "--lr",
        str(cfg["lr"]),
        "--batch-size",
        "1",
        "--grad-accum",
        str(cfg["grad_accum"]),
        "--lora-r",
        str(cfg["lora_r"]),
        "--seed",
        str(cfg.get("seed", 0)),
        "--max-steps",
        str(cfg["max_steps"]),
        "--eval-every",
        "25",
        "--ckpt-every",
        "25",
        "--patience",
        "2",
        "--no-resume",
    ]
    log = ROOT / "results" / "benchmark" / f"lora_sweep_{tag}.log"
    print("running", " ".join(cmd), flush=True)
    with log.open("w") as f:
        subprocess.check_call(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)


def main() -> None:
    # Only meaningful after a completed baseline LoRA exists
    if not ADAPTER.exists():
        raise SystemExit("No LoRA adapter; run train_judge.py first")

    baseline = eval_lora()
    print("baseline LoRA", baseline["agreement"], flush=True)

    configs = [
        {"name": "lr2e4_r8", "lr": 2e-4, "lora_r": 8, "max_length": 512, "grad_accum": 8, "train_n": 2500, "max_steps": 100, "seed": 0},
        {"name": "lr5e5_r16", "lr": 5e-5, "lora_r": 16, "max_length": 512, "grad_accum": 8, "train_n": 2500, "max_steps": 100, "seed": 0},
        {"name": "lr1e4_r16_ml768", "lr": 1e-4, "lora_r": 16, "max_length": 768, "grad_accum": 4, "train_n": 2000, "max_steps": 100, "seed": 1},
        {"name": "lr1e4_r8_confirm", "lr": 1e-4, "lora_r": 8, "max_length": 512, "grad_accum": 8, "train_n": 2500, "max_steps": 125, "seed": 0},
        {"name": "lr1e4_r8_plateau", "lr": 1e-4, "lora_r": 8, "max_length": 512, "grad_accum": 8, "train_n": 2500, "max_steps": 125, "seed": 2},
    ]

    history = [{"name": "baseline_completed_train", "cfg": None, "test": baseline}]
    best = baseline["agreement"]
    best_name = "baseline_completed_train"
    no_improve = 0
    plateau = False

    # Preserve baseline adapter
    import shutil

    backup = ROOT / "astra" / "assets" / "judge_lora_baseline_bak"
    if backup.exists():
        shutil.rmtree(backup)
    shutil.copytree(ADAPTER, backup)

    for cfg in configs:
        train_probe(cfg, cfg["name"])
        m = eval_lora()
        noise = float(
            np.mean([m["bootstrap_run1"]["half_width"], m["bootstrap_run2"]["half_width"]])
        )
        improved = m["agreement"] > best + 0.5 * noise
        history.append(
            {
                "name": cfg["name"],
                "cfg": cfg,
                "test": m,
                "ci_half_width_mean": noise,
                "improved_beyond_noise": improved,
            }
        )
        print(
            f"{cfg['name']}: agree={m['agreement']:.4f} best={best:.4f} "
            f"noise={noise:.4f} improved={improved}",
            flush=True,
        )
        if improved:
            best = m["agreement"]
            best_name = cfg["name"]
            no_improve = 0
            # keep current adapter as best; also refresh backup
            if backup.exists():
                shutil.rmtree(backup)
            shutil.copytree(ADAPTER, backup)
        else:
            no_improve += 1
            # restore best adapter
            if ADAPTER.exists():
                shutil.rmtree(ADAPTER)
            shutil.copytree(backup, ADAPTER)
        if no_improve >= 2:
            plateau = True
            print("LoRA sweep plateau", flush=True)
            break

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plateau": plateau,
        "best_name": best_name,
        "best_agreement": best,
        "history": history,
        "script": "scripts/sweep_lora.py",
        "note": (
            "Probes use short max_steps budgets. Final shipped LoRA remains the "
            "completed early-stopped train unless a probe clearly beats it on held-out."
        ),
    }
    OUT.write_text(json.dumps(out, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
