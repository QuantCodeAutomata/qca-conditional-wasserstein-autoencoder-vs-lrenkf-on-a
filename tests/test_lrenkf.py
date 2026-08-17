import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines.lrenkf import LREnKF


def test_lrenkf_fit_and_sample_shapes():
    np.random.seed(42)
    N, d_Y, d_X = 200, 6, 15
    Y_train = np.random.randn(N, d_Y)
    X_train = np.random.randn(N, d_X)
    model = LREnKF(rank=5)
    model.fit(Y_train, X_train)
    y_query = np.ones(d_Y)
    samples = model.sample(y_query, n_samples=100, X_prior_ensemble=X_train)
    assert samples.shape == (100, d_X)


def test_lrenkf_samples_no_nan():
    np.random.seed(0)
    N, d_Y, d_X = 100, 4, 10
    Y_train = np.random.randn(N, d_Y)
    X_train = np.random.randn(N, d_X)
    model = LREnKF(rank=4)
    model.fit(Y_train, X_train)
    y_query = np.zeros(d_Y)
    samples = model.sample(y_query, n_samples=50, X_prior_ensemble=X_train)
    assert not np.any(np.isnan(samples))


def test_lrenkf_mean_shift():
    # When y_query is far from training, samples should shift positively
    np.random.seed(1)
    N, d_Y, d_X = 500, 2, 4
    # X ~ N(0,I), Y = X[:, :2] + tiny noise  => near-linear observation
    X_train = np.random.randn(N, d_X)
    Y_train = X_train[:, :d_Y] + 0.01 * np.random.randn(N, d_Y)
    model = LREnKF(rank=2)
    model.fit(Y_train, X_train)
    y_high = np.array([5.0, 5.0])
    samples = model.sample(y_high, 200, X_train, obs_noise_std=0.01)
    # The Kalman update shifts the ensemble mean toward y_high;
    # both components should be substantially above zero (prior mean)
    assert samples[:, 0].mean() > 1.0, f"col0 mean={samples[:, 0].mean():.2f}"
    assert samples[:, 1].mean() > 1.0, f"col1 mean={samples[:, 1].mean():.2f}"


def test_lrenkf_single_sample():
    np.random.seed(0)
    Y_train = np.random.randn(50, 3)
    X_train = np.random.randn(50, 6)
    model = LREnKF(rank=3)
    model.fit(Y_train, X_train)
    samples = model.sample(np.zeros(3), 1, X_train)
    assert samples.shape == (1, 6)
