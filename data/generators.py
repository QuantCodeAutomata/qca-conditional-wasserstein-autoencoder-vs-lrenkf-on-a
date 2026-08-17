"""Synthetic data generators for CWAE vs LREnKF experiments."""

import numpy as np


# ---------------------------------------------------------------------------
# Exp 1 — Nonlinear manifold
# ---------------------------------------------------------------------------

def generate_manifold_data(N, d_U, seed=None):
    """Generate nonlinear-manifold data (exp_1).

    Parameters
    ----------
    N : int
        Number of samples.
    d_U : int
        Latent dimension.  d_X = 5*d_U, d_Y = 2*d_U.
    seed : int or None

    Returns
    -------
    Y : ndarray, shape (N, d_Y)
    X : ndarray, shape (N, d_X)
    """
    rng = np.random.default_rng(seed)
    d_X = 5 * d_U
    d_Y = 2 * d_U

    xi = rng.standard_normal((N, d_U))

    psi = np.concatenate([
        np.tanh(xi),
        np.tanh(xi ** 2 - 0.5),
        np.sin(xi),
        np.cos(xi),
    ], axis=1)  # (N, 4*d_U)

    V = rng.standard_normal((N, d_X))
    X = np.concatenate([xi, psi], axis=1) + 1e-2 * V  # (N, 5*d_U)

    Y_clean = X[:, :d_Y]
    eps = rng.standard_normal((N, d_Y))
    Y = Y_clean ** 3 + 0.4 * eps

    return Y, X


# ---------------------------------------------------------------------------
# Exp 2 — Spherical posterior
# ---------------------------------------------------------------------------

def generate_spherical_data(N, d_X=2, sigma=0.2, seed=None):
    """Generate spherical-posterior data (exp_2).

    Parameters
    ----------
    N : int
    d_X : int
    sigma : float
        Observation noise std.
    seed : int or None

    Returns
    -------
    Y : ndarray, shape (N, 1)
    X : ndarray, shape (N, d_X)
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, d_X))
    eps = rng.standard_normal((N, 1))
    Y = (X ** 2).sum(axis=1, keepdims=True) + sigma * eps
    return Y, X


# ---------------------------------------------------------------------------
# Exp 3 — Flow-field reconstruction
# ---------------------------------------------------------------------------

def get_obs_indices(grid_size=48, n_obs=9):
    """Return flat pixel indices for a n_obs × n_obs subgrid of the u_x channel.

    The u_x channel occupies the first grid_size**2 elements of the flattened
    snapshot vector [u_x.flatten(), u_y.flatten()].

    Parameters
    ----------
    grid_size : int
        Side length of the square grid (default 48).
    n_obs : int
        Number of evenly-spaced observation points per axis (default 9).

    Returns
    -------
    list of int, length n_obs**2
    """
    rows = np.linspace(0, grid_size - 1, n_obs).astype(int)
    cols = np.linspace(0, grid_size - 1, n_obs).astype(int)
    return [int(r * grid_size + c) for r in rows for c in cols]


def generate_flow_data(N, d_X=4608, gamma=0.0, sigma=0.01, seed=None):
    """Generate synthetic 2-D flow-field snapshots (exp_3).

    Simulates a Kármán vortex street past a cylinder via phase-modulated
    analytical base flow on a 48×48 grid (u_x, u_y channels → 4608 dims).

    Parameters
    ----------
    N : int
        Number of snapshots.
    d_X : int
        State dimension (must equal 2 * 48**2 = 4608).
    gamma : float
        Additive Gaussian noise std on X (process noise).
    sigma : float
        Observation noise std on Y.
    seed : int or None

    Returns
    -------
    Y       : ndarray, shape (N, 81)   — sparse u_x observations
    X       : ndarray, shape (N, 4608) — noisy snapshots
    X_clean : ndarray, shape (N, 4608) — clean snapshots
    """
    assert d_X == 4608, "d_X must equal 2*48**2 = 4608"
    rng = np.random.default_rng(seed)

    grid_size = 48
    x_vals = np.linspace(-2, 6, grid_size)
    y_vals = np.linspace(-2, 2, grid_size)
    xx, yy = np.meshgrid(x_vals, y_vals)  # both (48, 48), row = y, col = x

    r = np.sqrt(xx ** 2 + yy ** 2)
    inside = r < 0.5
    u_base = 1.0 - np.exp(-r ** 2 / (0.5 ** 2))
    u_base[inside] = 0.0

    snapshots = np.empty((N, d_X), dtype=np.float32)
    for k in range(N):
        phase = 2.0 * np.pi * k / N
        arg = 2.0 * np.pi * yy / 2.0 + phase

        u_x = u_base * (1.0 + 0.3 * np.sin(arg)) + 0.01 * rng.standard_normal((grid_size, grid_size))
        u_y = 0.3 * np.cos(arg) * u_base

        u_x[inside] = 0.0
        u_y[inside] = 0.0

        snapshots[k] = np.concatenate([u_x.ravel(), u_y.ravel()])

    X_clean = snapshots
    X = X_clean + gamma * rng.standard_normal(X_clean.shape).astype(np.float32)

    obs_indices = get_obs_indices(grid_size=grid_size, n_obs=9)
    d_Y = len(obs_indices)  # 81
    eps = rng.standard_normal((N, d_Y)).astype(np.float32)
    Y = X[:, obs_indices] + sigma * eps

    return Y, X, X_clean
