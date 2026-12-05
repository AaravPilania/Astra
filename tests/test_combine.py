from astra.eval.combine import combine_signals
from astra.eval.deterministic import DeterministicSummary
from astra.eval.shift import ShiftResult


def _shift(sig: bool) -> ShiftResult:
    return ShiftResult(
        mmd=0.2 if sig else 0.01,
        mmd_pvalue=0.01 if sig else 0.8,
        classifier_auc=0.9 if sig else 0.5,
        classifier_pvalue=0.02 if sig else 0.7,
        mean_cosine=0.7 if sig else 0.98,
        paired_cosine_pvalue=0.01 if sig else 0.8,
        n_baseline=10,
        n_candidate=10,
        n_permutations=50,
        significant=sig,
        alpha=0.05,
    )


def _det(sig: bool) -> DeterministicSummary:
    return DeterministicSummary(
        n=10,
        json_fail_rate=0.5 if sig else 0.0,
        format_fail_rate=0.0,
        refusal_rate_baseline=0.0,
        refusal_rate_candidate=0.1 if sig else 0.0,
        refusal_delta=0.1 if sig else 0.0,
        mean_length_ratio=1.0,
        length_outlier_rate=0.2 if sig else 0.0,
        fail_rate=0.4 if sig else 0.0,
        significant=sig,
        cases=[],
    )


def test_clean_when_no_votes():
    d = combine_signals(_shift(False), None, _det(False))
    assert d.severity == "clean"
    assert d.drifted is False


def test_drift_on_shift():
    d = combine_signals(_shift(True), None, _det(False))
    assert d.drifted is True
    assert d.votes["shift"] is True
