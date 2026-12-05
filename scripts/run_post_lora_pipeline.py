#!/usr/bin/env python3
"""
After LoRA training finishes: dual-run eval → conditional LoRA sweep →
pref ranker sweep → latency → seeded rescore with winner → export frontend.

Idempotent enough to re-run; does not retrain the main LoRA run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    adapter = ROOT / "astra" / "assets" / "judge_lora"
    train_metrics = ROOT / "results" / "benchmark" / "judge_train.json"
    if not adapter.exists():
        raise SystemExit("Missing LoRA adapter; finish train_judge.py first")
    meta = json.loads(train_metrics.read_text()) if train_metrics.exists() else {}
    print("LoRA status:", meta.get("status"), "best_val", meta.get("best_val_loss"), flush=True)

    # 1) Dual-run held-out comparison (base + pref + lora)
    run([PY, "-u", "scripts/eval_all_judges.py"])

    je = json.loads((ROOT / "results" / "benchmark" / "judge_eval.json").read_text())
    selected = je["selected_model"]
    models = {k: v["agreement"] for k, v in je["models"].items()}
    print("selected:", selected, models, flush=True)

    pref_agree = models.get("pref_ranker_minilm_logreg", 0)
    lora_agree = models.get("lora_qwen05b_pairwise", 0)
    competitive = lora_agree >= pref_agree - 0.03  # within ~3pp of pref

    # 2) Sweeps until plateau
    if competitive and "lora_qwen05b_pairwise" in models:
        print("LoRA competitive — running LoRA sweep probes", flush=True)
        run([PY, "-u", "scripts/sweep_lora.py"])
        run([PY, "-u", "scripts/eval_all_judges.py"])  # re-eval after sweep
        je = json.loads((ROOT / "results" / "benchmark" / "judge_eval.json").read_text())
        selected = je["selected_model"]

    print("sweeping pref ranker until plateau", flush=True)
    run([PY, "-u", "scripts/sweep_pref_ranker.py"])
    # Re-eval after possible pref update
    run([PY, "-u", "scripts/eval_all_judges.py"])
    je = json.loads((ROOT / "results" / "benchmark" / "judge_eval.json").read_text())
    selected = je["selected_model"]
    print("final selected:", selected, flush=True)

    # 3) Latency on shipped judge
    which = {
        "pref_ranker_minilm_logreg": "pref",
        "lora_qwen05b_pairwise": "lora",
        "base_pairwise_logprob": "base",
    }.get(selected, "pref")
    run([PY, "-u", "scripts/measure_latency.py", "--which", which, "--n-pairs", "64"])

    # 4) Seeded drift rescore with winner
    if selected.startswith("pref"):
        run([PY, "-u", "scripts/rescore_with_pref_ranker.py"])
    elif selected.startswith("lora"):
        run([PY, "-u", "scripts/rescore_judge.py", "--which", "ft", "--write-evals", "ft"])
    else:
        run([PY, "-u", "scripts/rescore_judge.py", "--which", "base", "--write-evals", "base"])

    run([PY, "-u", "scripts/export_frontend_data.py"])
    print("pipeline done", flush=True)


if __name__ == "__main__":
    main()
