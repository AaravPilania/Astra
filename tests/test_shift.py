"""Unit tests for embedding shift statistics."""

from __future__ import annotations

import numpy as np

from astra.eval.shift import mmd_squared, run_shift_test


def test_mmd_identical_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    assert mmd_squared(x, x.copy()) < 0.05


def test_mmd_detects_mean_shift():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 16)).astype(np.float32)
    y = rng.normal(loc=1.5, size=(50, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-8
    res = run_shift_test(x, y, n_perm=50, seed=0)
    assert res.mmd > 0.01
    assert res.mmd_pvalue < 0.1


def test_control_often_insignificant():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 16)).astype(np.float32)
    y = x + rng.normal(scale=0.01, size=x.shape).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-8
    res = run_shift_test(x, y, n_perm=40, seed=0)
    # Soft assertion: p should not be extremely small for near-identical noise
    assert res.mmd_pvalue > 0.01
