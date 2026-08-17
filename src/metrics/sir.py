import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _psi(xi: np.ndarray) -> np.ndarray:
    """
    Nonlinear embedding used in exp_1 (nonlinear manifold).

    Args:
        xi: shape (batch, d_U)
    Returns:
        shape (batch, 4 * d_U)
    """
    return np.concatenate([
        np.tanh(xi),
        np.tanh(xi ** 2 - 0.5),
        np.sin(xi),
        np.cos(xi),
    ], axis=1)


def _systematic_resample(
    weights: np.ndarray,
    n_out: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Systematic resampling.

    Args:
        weights: normalised importance weights, shape (N,)
        n_out: number of output indices
        rng: NumPy random generator
    Returns:
        Integer indices into weights, shape (n_out,)
    """
    N = len(weights)
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0  # guard against floating-point drift
    # Evenly-spaced strata with a single random offset
    positions = (np.arange(n_out, dtype=np.float64) + rng.uniform()) / n_out
    return np.searchsorted(cumsum, positions)


# ---------------------------------------------------------------------------
# exp_1  — nonlinear manifold posterior
# ---------------------------------------------------------------------------

def sir_reference_posterior_manifold(
    y_query: np.ndarray,
    d_U: int,
    n_particles: int = 5_000_000,
    sigma_obs: float = 0.4,
    gamma: float = 1e-2,
    batch_size: int = 100_000,
    seed: int = 0,
) -> np.ndarray:
    """
    Sampling Importance Resampling (SIR) reference posterior for exp_1.

    Forward model:
        xi ~ N(0, I_{d_U})
        X  = [xi; psi(xi)] + gamma * N(0, I_{d_X})      d_X = 5 * d_U
        Y  = X[:d_Y] ** 3  + sigma_obs * N(0, I_{d_Y})

    Args:
        y_query: fixed observation, shape (d_Y,)
        d_U: latent dimension
        n_particles: total proposal particles
        sigma_obs: observation noise standard deviation
        gamma: process noise level
        batch_size: particles per batch (memory control)
        seed: random seed
    Returns:
        Resampled X particles, shape (1000, d_X)
    """
    rng = np.random.default_rng(seed)
    d_X = 5 * d_U
    d_Y = y_query.shape[0]

    inv_var = 1.0 / (sigma_obs ** 2)

    all_X = []
    all_log_w = []

    remaining = n_particles
    while remaining > 0:
        bs = min(batch_size, remaining)
        remaining -= bs

        # Draw latent samples and compute state
        xi = rng.standard_normal((bs, d_U))
        X_batch = np.concatenate([xi, _psi(xi)], axis=1)  # (bs, d_X)
        X_batch += gamma * rng.standard_normal((bs, d_X))

        # Predicted observation: nonlinear h(x) = x[:d_Y]^3
        Y_pred = X_batch[:, :d_Y] ** 3  # (bs, d_Y)

        # Log-importance weights (up to additive constant)
        residual = y_query - Y_pred          # (bs, d_Y)
        log_w_batch = -0.5 * inv_var * np.sum(residual ** 2, axis=1)  # (bs,)

        all_X.append(X_batch)
        all_log_w.append(log_w_batch)

    X_all = np.concatenate(all_X, axis=0)          # (n_particles, d_X)
    log_w = np.concatenate(all_log_w, axis=0)      # (n_particles,)

    # Numerically stable normalisation
    log_w -= log_w.max()
    w = np.exp(log_w)
    w /= w.sum()

    indices = _systematic_resample(w, n_out=1000, rng=rng)
    return X_all[indices]


# Alias used by exp1 experiment script
sir_reference_posterior = sir_reference_posterior_manifold


# ---------------------------------------------------------------------------
# exp_2  — spherical posterior
# ---------------------------------------------------------------------------

def sir_reference_posterior_spherical(
    y_query: np.ndarray,
    n_particles: int = 5_000_000,
    d_X: int = 2,
    sigma_obs: float = 0.2,
    batch_size: int = 100_000,
    seed: int = 0,
) -> np.ndarray:
    """
    Sampling Importance Resampling (SIR) reference posterior for exp_2.

    Forward model:
        X ~ N(0, I_{d_X})
        Y = sum(X ** 2) + sigma_obs * N(0, 1)

    Args:
        y_query: scalar observation, shape (1,) or ()
        n_particles: total proposal particles
        d_X: state dimension (number of components)
        sigma_obs: observation noise standard deviation
        batch_size: particles per batch (memory control)
        seed: random seed
    Returns:
        Resampled X particles, shape (1000, d_X)
    """
    rng = np.random.default_rng(seed)
    y_scalar = float(np.squeeze(y_query))
    inv_var = 1.0 / (sigma_obs ** 2)

    all_X = []
    all_log_w = []

    remaining = int(n_particles)
    while remaining > 0:
        bs = min(int(batch_size), remaining)
        remaining -= bs

        X_batch = rng.standard_normal((bs, d_X))                # (bs, d_X)
        y_pred = np.sum(X_batch ** 2, axis=1)                   # (bs,)
        log_w_batch = -0.5 * inv_var * (y_scalar - y_pred) ** 2

        all_X.append(X_batch)
        all_log_w.append(log_w_batch)

    X_all = np.concatenate(all_X, axis=0)
    log_w = np.concatenate(all_log_w, axis=0)

    log_w -= log_w.max()
    w = np.exp(log_w)
    w /= w.sum()

    indices = _systematic_resample(w, n_out=1000, rng=rng)
    return X_all[indices]
