import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generators import generate_manifold_data, generate_spherical_data, generate_flow_data, get_obs_indices


def test_manifold_data_shapes():
    Y, X = generate_manifold_data(100, d_U=3, seed=42)
    assert X.shape == (100, 15), f'X shape {X.shape}'
    assert Y.shape == (100, 6), f'Y shape {Y.shape}'


def test_manifold_data_shapes_d_U2():
    Y, X = generate_manifold_data(50, d_U=2, seed=0)
    assert X.shape == (50, 10)
    assert Y.shape == (50, 4)


def test_manifold_no_nan():
    Y, X = generate_manifold_data(200, d_U=4, seed=1)
    assert not np.any(np.isnan(X))
    assert not np.any(np.isnan(Y))


def test_spherical_data_shapes():
    Y, X = generate_spherical_data(100, d_X=2, sigma=0.2, seed=42)
    assert X.shape == (100, 2)
    assert Y.shape == (100, 1)


def test_spherical_y_positive_trend():
    # Y ~ sum(X^2) so should be positive on average
    Y, X = generate_spherical_data(10000, d_X=2, sigma=0.2, seed=0)
    # E[sum(X_i^2)] = d_X = 2
    assert abs(Y.mean() - 2.0) < 0.5


def test_flow_data_shapes():
    Y, X, X_clean = generate_flow_data(20, gamma=0.0, sigma=0.01, seed=42)
    assert X.shape == (20, 4608)
    assert X_clean.shape == (20, 4608)
    assert Y.shape[0] == 20
    assert Y.shape[1] == 81  # 9x9 observation


def test_obs_indices_count():
    idx = get_obs_indices(grid_size=48, n_obs=9)
    assert len(idx) == 81
    assert all(0 <= i < 48 * 48 for i in idx)


def test_manifold_reproducible():
    Y1, X1 = generate_manifold_data(50, d_U=2, seed=7)
    Y2, X2 = generate_manifold_data(50, d_U=2, seed=7)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(Y1, Y2)
