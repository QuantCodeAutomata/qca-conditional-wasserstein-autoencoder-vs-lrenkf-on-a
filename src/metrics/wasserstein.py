import numpy as np
import ot  # POT library


def wasserstein2(X: np.ndarray, Y: np.ndarray, reg: float = 0.05) -> float:
    """
    Compute Wasserstein-2 distance between two empirical distributions.
    Uses POT library with entropic regularization for large problems and
    exact EMD for small ones.

    Args:
        X: samples from distribution 1, shape (n, d)
        Y: samples from distribution 2, shape (m, d)
        reg: Sinkhorn regularization strength (0 selects exact EMD, but 0
             is not passed here — set reg > 0 to enable entropic mode for
             large n or d)
    Returns:
        W2 distance (square root of the squared-Euclidean optimal transport cost)
    """
    n, d = X.shape
    m = Y.shape[0]

    a = np.ones(n) / n  # uniform source weights
    b = np.ones(m) / m  # uniform target weights

    M = ot.dist(X, Y, metric='sqeuclidean')

    if reg > 0 and (n > 500 or d > 50):
        # Entropic regularization (Sinkhorn) for large problems
        cost = ot.sinkhorn2(a, b, M, reg=reg)
    else:
        # Exact EMD for small problems
        cost = ot.emd2(a, b, M)

    return float(np.sqrt(max(cost, 0.0)))


# Alias used by experiment scripts
compute_w2 = wasserstein2
