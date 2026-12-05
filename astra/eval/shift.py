"""Distribution-shift tests on response embeddings: MMD + classifier two-sample."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ShiftResult:
    mmd: float
    mmd_pvalue: float
    classifier_auc: float
    classifier_pvalue: float
    mean_cosine: float
    paired_cosine_pvalue: float
    n_baseline: int
    n_candidate: int
    n_permutations: int
    significant: bool
    alpha: float

    def to_dict(self) -> dict:
        return asdict(self)


def _rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    # ||x-y||^2 = ||x||^2 + ||y||^2 - 2 x·y ; embeddings are L2-normalised → 2-2x·y
    xx = np.sum(x * x, axis=1)[:, None]
    yy = np.sum(y * y, axis=1)[None, :]
    dist = np.maximum(xx + yy - 2.0 * x @ y.T, 0.0)
    return np.exp(-gamma * dist)


def mmd_squared(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """
    Biased MMD^2 with RBF kernel (Gretton et al.).

    We use the biased estimator because the unbiased U-statistic is often
    negative for small, high-diversity response sets (within-pair kernel
    mass can exceed cross terms), which collapses the permutation test.
    """
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        return 0.0
    if gamma is None:
        # median heuristic on pooled pairwise distances (sample for speed)
        pooled = np.vstack([x, y])
        idx = np.random.default_rng(0).choice(
            len(pooled), size=min(64, len(pooled)), replace=False
        )
        sample = pooled[idx]
        d = np.sqrt(
            np.maximum(
                2.0 - 2.0 * sample @ sample.T,
                0.0,
            )
        )
        med = float(np.median(d[np.triu_indices_from(d, k=1)]))
        gamma = 1.0 / (2.0 * (med**2 + 1e-8))

    kxx = _rbf_kernel(x, x, gamma)
    kyy = _rbf_kernel(y, y, gamma)
    kxy = _rbf_kernel(x, y, gamma)
    mmd = float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())
    return float(max(mmd, 0.0))


def permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    statistic_fn,
    n_perm: int = 200,
    seed: int = 0,
) -> tuple[float, float]:
    """Two-sample permutation test. Returns (observed, p-value)."""
    rng = np.random.default_rng(seed)
    observed = float(statistic_fn(x, y))
    pooled = np.vstack([x, y])
    n = len(x)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        xp, yp = pooled[:n], pooled[n:]
        if float(statistic_fn(xp, yp)) >= observed - 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return observed, float(p)


def classifier_two_sample(
    x: np.ndarray,
    y: np.ndarray,
    n_perm: int = 100,
    seed: int = 0,
) -> tuple[float, float]:
    """
    Train a linear probe to separate baseline vs candidate embeddings.
    AUC via 5-fold CV; p-value via label permutation.
    """
    rng = np.random.default_rng(seed)
    n, m = len(x), len(y)
    features = np.vstack([x, y])
    labels = np.array([0] * n + [1] * m)

    def auc_for(labs: np.ndarray) -> float:
        if len(np.unique(labs)) < 2:
            return 0.5
        clf = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(max_iter=500, solver="lbfgs"),
        )
        # Stratified CV needs enough samples per class
        folds = min(5, int(labs.sum()), int((1 - labs).sum()), n, m)
        if folds < 2:
            clf.fit(features, labs)
            proba = clf.predict_proba(features)[:, 1]
            from sklearn.metrics import roc_auc_score

            return float(roc_auc_score(labs, proba))
        scores = cross_val_score(
            clf, features, labs, cv=folds, scoring="roc_auc", n_jobs=1
        )
        return float(np.mean(scores))

    observed = auc_for(labels)
    count = 0
    for _ in range(n_perm):
        perm = labels.copy()
        rng.shuffle(perm)
        if auc_for(perm) >= observed - 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return observed, float(p)


def mean_pairwise_cosine(x: np.ndarray, y: np.ndarray) -> float:
    """Mean cosine between paired rows if same length, else mean of all pairs (sampled)."""
    if len(x) == len(y):
        return float(np.mean(np.sum(x * y, axis=1)))
    rng = np.random.default_rng(0)
    n = min(200, len(x) * len(y))
    ix = rng.integers(0, len(x), size=n)
    iy = rng.integers(0, len(y), size=n)
    return float(np.mean(np.sum(x[ix] * y[iy], axis=1)))


def paired_cosine_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_perm: int = 200,
    seed: int = 0,
) -> tuple[float, float]:
    """
    Paired test: observed mean cosine vs null from randomly swapping
    each pair's assignment (sign-flip of difference from self-cosine).

    For identical texts cosine≈1; for regressions it drops. We compare
    observed mean paired cosine against a null that shuffles candidate
    responses across prompts (breaks pairing).
    """
    if len(x) != len(y) or len(x) < 3:
        cos = mean_pairwise_cosine(x, y)
        return cos, 1.0
    rng = np.random.default_rng(seed)
    observed = float(np.mean(np.sum(x * y, axis=1)))
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(y))
        null = float(np.mean(np.sum(x * y[perm], axis=1)))
        # Lower cosine = more drift; count nulls at least as extreme (≤ observed)
        if null <= observed + 1e-12:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return observed, float(p)


def run_shift_test(
    baseline_emb: np.ndarray,
    candidate_emb: np.ndarray,
    *,
    n_perm: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> ShiftResult:
    mmd, mmd_p = permutation_pvalue(
        baseline_emb,
        candidate_emb,
        lambda a, b: mmd_squared(a, b),
        n_perm=n_perm,
        seed=seed,
    )
    auc, auc_p = classifier_two_sample(
        baseline_emb, candidate_emb, n_perm=min(100, n_perm), seed=seed + 1
    )
    cos, paired_p = paired_cosine_pvalue(
        baseline_emb, candidate_emb, n_perm=n_perm, seed=seed + 2
    )
    # Also flag very low absolute mean cosine (paired texts drifted hard)
    low_cosine = cos < 0.85
    significant = (
        (mmd_p < alpha)
        or (auc_p < alpha and auc > 0.65)
        or (paired_p < alpha and low_cosine)
        or (low_cosine and cos < 0.75)
    )
    return ShiftResult(
        mmd=mmd,
        mmd_pvalue=mmd_p,
        classifier_auc=auc,
        classifier_pvalue=auc_p,
        mean_cosine=cos,
        paired_cosine_pvalue=paired_p,
        n_baseline=len(baseline_emb),
        n_candidate=len(candidate_emb),
        n_permutations=n_perm,
        significant=significant,
        alpha=alpha,
    )
