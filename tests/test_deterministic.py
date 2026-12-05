from astra.eval.deterministic import run_deterministic


def test_json_and_length_failures():
    baseline = ['{"a":1}', "short answer", "Paris is the capital."]
    candidate = ["not json", "x" * 500, "Paris is the capital."]
    ids = ["1", "2", "3"]
    summary = run_deterministic(
        baseline,
        candidate,
        ids,
        expect_json=[True, False, False],
        format_expect=[None, None, {"contains": "Paris"}],
        fail_rate_threshold=0.3,
    )
    assert summary.json_fail_rate == 1.0
    assert summary.length_outlier_rate > 0
    assert summary.fail_rate >= 0.3
    assert summary.significant


def test_clean_pass():
    texts = ["Hello world", "42", '{"ok": true}']
    summary = run_deterministic(
        texts,
        texts,
        ["a", "b", "c"],
        expect_json=[False, False, True],
        fail_rate_threshold=0.15,
    )
    assert summary.fail_rate == 0.0
    assert not summary.significant
