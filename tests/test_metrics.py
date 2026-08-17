import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics.wasserstein import wasserstein2
from src.utils.common import relative_mse


def test_w2_identical_distributions():
    X = np.random.randn(100, 2)
    w2 = wasserstein2(X, X.copy(), reg=0.1)
    assert w2 < 0.5, f'W2 of identical distributions should be near 0, got {w2}'


def test_w2_separated_distributions():
    X = np.random.randn(100, 2)
    Y = np.random.randn(100, 2) + 10.0  # far away
    w2 = wasserstein2(X, Y, reg=0.1)
    assert w2 > 5.0, f'W2 of separated distributions should be large, got {w2}'


def test_w2_nonnegative():
    X = np.random.randn(50, 5)
    Y = np.random.randn(50, 5)
    w2 = wasserstein2(X, Y, reg=0.1)
    assert w2 >= 0.0


def test_w2_symmetry():
    np.random.seed(42)
    X = np.random.randn(50, 3)
    Y = np.random.randn(50, 3)
    w2_xy = wasserstein2(X, Y, reg=0.1)
    w2_yx = wasserstein2(Y, X, reg=0.1)
    assert abs(w2_xy - w2_yx) < 1.0, f'W2 asymmetry: {w2_xy} vs {w2_yx}'


def test_relative_mse_zero():
    x = np.array([1.0, 2.0, 3.0])
    assert relative_mse(x, x) < 1e-10


def test_relative_mse_known():
    x_true = np.array([1.0, 0.0, 0.0])
    x_pred = np.array([2.0, 0.0, 0.0])  # error = 1.0, norm^2 = 1.0 -> relative = 1.0
    rms = relative_mse(x_pred, x_true)
    assert abs(rms - 1.0) < 1e-6


def test_relative_mse_nonnegative():
    x = np.random.randn(100)
    y = np.random.randn(100)
    assert relative_mse(x, y) >= 0.0
