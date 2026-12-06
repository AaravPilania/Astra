"""Lock the honest headline numbers committed under results/."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_summary_exists_and_detection_complete():
    path = ROOT / "results" / "benchmark" / "benchmark_summary.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["n_regression_setups"] >= 5
    assert data["n_controls"] >= 3
    assert data["detection_rate"]["astra_combined"] == 1.0
    # Pref-ranker judge votes on the T=0.8 stochastic control → FAR matches baselines.
    assert data["false_alarm_rate"]["astra_combined"] == 0.25
    assert data["false_alarm_rate"]["exact_match_baseline"] == 0.25
    assert data["false_alarm_rate"]["cosine_threshold_baseline"] == 0.25
    assert data["detection_rate"]["judge"] == 0.8


def test_frontend_data_mirrors_evals():
    idx = json.loads((ROOT / "frontend" / "public" / "data" / "index.json").read_text())
    assert idx["n"] >= 3
    for item in idx["evals"]:
        slim = ROOT / "frontend" / "public" / "data" / f"{item['id']}.json"
        assert slim.exists(), slim
        full = ROOT / "results" / "evals" / f"{item['id']}.json"
        assert full.exists(), full


def test_judge_calibration_from_mt_bench():
    path = ROOT / "results" / "benchmark" / "judge_calibration.json"
    data = json.loads(path.read_text())
    assert "lmsys/mt_bench_human_judgments" in data.get("pair_sources", [])
    assert data["n_scored"] >= 20
    assert 0.0 <= data["agreement"] <= 1.0


def test_heldout_pref_ranker_beats_baseline_and_lora():
    stamped = sorted(
        p
        for p in (ROOT / "results" / "benchmark").glob("judge_eval_*.json")
        if re.fullmatch(r"judge_eval_\d{8}T\d{6}Z\.json", p.name)
    )
    assert stamped, "expected timestamped judge_eval_<UTC>.json"
    data = json.loads(stamped[-1].read_text())
    assert data["n_test"] == 256
    assert "lmsys/mt_bench" in data["test_source"]
    models = data["models"]
    pref = models["pref_ranker_minilm_logreg"]["agreement"]
    base = models["base_pairwise_logprob"]["agreement"]
    assert pref > base
    assert data["selected_model"] == "pref_ranker_minilm_logreg"
    # LoRA completed but must not silently beat selection without updating selected_model
    if "lora_qwen05b_pairwise" in models:
        assert models["lora_qwen05b_pairwise"]["agreement"] < pref
    # Dual-run consistency if present
    if data.get("dual_run_consistency"):
        for name, row in data["dual_run_consistency"].items():
            assert row["match"], name
    assert (ROOT / "astra" / "assets" / "pref_ranker.joblib").exists()


def test_latency_artifact_has_two_runs_and_hardware():
    path = ROOT / "results" / "benchmark" / "latency.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["hardware"]["cpu_count"] >= 1
    assert data["per_pair"]["n_runs"] >= 2
    assert data["per_pair"]["pooled_p50"] is not None
    assert data["e2e_drift_check"]["wall_p50"] is not None
