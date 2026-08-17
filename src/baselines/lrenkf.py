import numpy as np


class LREnKF:
    """Low-Rank Ensemble Kalman Filter for conditional sampling."""

    def __init__(self, rank: int = 20):
        self.rank = rank

    def fit(self, Y_train: np.ndarray, X_train: np.ndarray) -> 'LREnKF':
        """
        Fit the LREnKF model using training ensemble pairs (Y, X).
        Store ensemble statistics for low-rank update.

        Args:
            Y_train: observations, shape (N, d_Y)
            X_train: states, shape (N, d_X)
        Returns:
            self
        """
        N, d_X = X_train.shape
        _, d_Y = Y_train.shape

        self.d_X = d_X
        self.d_Y = d_Y

        self.X_mean = X_train.mean(axis=0)
        self.Y_mean = Y_train.mean(axis=0)

        scale = np.sqrt(N - 1)
        A_X = (X_train - self.X_mean) / scale   # (N, d_X)
        A_Y = (Y_train - self.Y_mean) / scale   # (N, d_Y)

        self.A_Y = A_Y  # retained for Kalman gain computation

        # Truncated SVD of A_X: low-rank approximation of state anomalies
        r = min(self.rank, N, d_X)
        U, S, Vt = np.linalg.svd(A_X, full_matrices=False)
        self.U_r = U[:, :r]    # (N, r)
        self.S_r = S[:r]       # (r,)
        self.Vt_r = Vt[:r, :]  # (r, d_X)

        return self

    def sample(
        self,
        y_query: np.ndarray,
        n_samples: int,
        X_prior_ensemble: np.ndarray,
        obs_noise_std: float = 0.4,
    ) -> np.ndarray:
        """
        Generate n_samples conditional samples from P(X | Y = y_query).
        Uses ensemble Kalman update with low-rank approximation.

        Args:
            y_query: observation vector, shape (d_Y,)
            n_samples: number of posterior samples to return
            X_prior_ensemble: prior ensemble, shape (M, d_X)
            obs_noise_std: observation noise standard deviation
        Returns:
            Posterior samples, shape (n_samples, d_X)
        """
        rng = np.random.default_rng()
        M = X_prior_ensemble.shape[0]

        # Bootstrap prior ensemble to requested size
        idx = rng.integers(0, M, size=n_samples)
        X_ens = X_prior_ensemble[idx].copy()  # (n_samples, d_X)

        # Low-rank Kalman gain:
        #   C_XY_lr = A_X_lr.T @ A_Y  where A_X_lr = U_r diag(S_r) Vt_r
        #           = Vt_r.T @ diag(S_r) @ (U_r.T @ A_Y)
        #   C_YY    = A_Y.T @ A_Y
        #   K       = C_XY_lr @ (C_YY + R)^{-1}
        R = obs_noise_std ** 2 * np.eye(self.d_Y)
        U_r_T_A_Y = self.U_r.T @ self.A_Y           # (r, d_Y)
        C_XY_lr = self.Vt_r.T @ (self.S_r[:, None] * U_r_T_A_Y)  # (d_X, d_Y)
        C_YY = self.A_Y.T @ self.A_Y                # (d_Y, d_Y)
        K = C_XY_lr @ np.linalg.solve(C_YY + R, np.eye(self.d_Y))  # (d_X, d_Y)

        # Observation operator H: H @ x = x[:d_Y]
        y_ens = X_ens[:, : self.d_Y]               # (n_samples, d_Y)

        # Perturbed observations (stochastic EnKF)
        noise = rng.standard_normal((n_samples, self.d_Y)) * obs_noise_std

        # Kalman update: x_analysis = x_prior + K @ (y_obs - H x_prior + noise)
        innovation = y_query - y_ens + noise        # (n_samples, d_Y)
        X_ens += (K @ innovation.T).T               # (n_samples, d_X)

        return X_ens
