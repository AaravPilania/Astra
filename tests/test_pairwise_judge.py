from astra.eval.pairwise_judge import format_pair


def test_format_pair_mentions_a_and_b():
    msgs = format_pair("What is 2+2?", "4", "22")
    assert msgs[0]["role"] == "system"
    user = msgs[1]["content"]
    assert "Answer A: 4" in user
    assert "Answer B: 22" in user
    assert "Reply A or B" in user


def test_judge_dataset_manifest_if_present():
    from pathlib import Path
    import json

    manifest = Path(__file__).resolve().parents[1] / "data" / "judge" / "MANIFEST.json"
    if not manifest.exists():
        return
    data = json.loads(manifest.read_text())
    assert data["test_n"] >= 200
    assert data["train_n"] >= 100
    assert "lmsys/mt_bench_human_judgments" in data["test_source"]
