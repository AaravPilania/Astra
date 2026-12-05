"""Lock the honest headline numbers committed under results/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_summary_exists_and_beats_baselines_on_far():
    path = ROOT / "results" / "benchmark" / "benchmark_summary.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["n_regression_setups"] >= 5
    assert data["n_controls"] >= 3
    assert data["detection_rate"]["astra_combined"] == 1.0
    assert data["false_alarm_rate"]["astra_combined"] == 0.0
    # Baselines false-alarm on the stochastic control
    assert data["false_alarm_rate"]["exact_match_baseline"] > 0
    assert data["false_alarm_rate"]["cosine_threshold_baseline"] > 0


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
