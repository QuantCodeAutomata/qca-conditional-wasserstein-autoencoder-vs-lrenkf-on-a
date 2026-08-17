# AGENTS.md — Repository Knowledge Base

## Project Overview
Reproduction of Conditional Wasserstein Autoencoder (CWAE) experiments vs LREnKF baseline.
Three experiments: nonlinear manifold (exp_1), spherical posterior (exp_2), flow reconstruction (exp_3).

## Key Design Decisions
- PyTorch for all CWAE neural network modules
- POT (Python Optimal Transport) for Wasserstein-2:
  - POT 0.9.7: `ot.sinkhorn2` and `ot.emd2` both return a scalar directly (no `[0]` indexing)
  - `wasserstein2(X, Y)` uses Sinkhorn (reg=0.05) when n>500 or d>50, exact EMD otherwise
  - Returns sqrt(cost) so result is the W2 distance (not squared)
- LREnKF: truncated SVD of anomaly matrix A_X (rank r); Kalman gain via
  K = Vt_r.T @ diag(S_r) @ (U_r.T @ A_Y) @ (A_Y.T @ A_Y + R)^{-1}
  Observation operator H = identity on first d_Y components
- SIR reference posterior: log-weight trick for numerical stability with 5e6 particles
  - Batched (default 100k/batch) for memory efficiency
  - Systematic resampling returns 1000 particles
  - Manifold (exp_1): d_X = 5 * d_U (xi + psi(xi)); psi = [tanh, tanh(x²-0.5), sin, cos]
  - Spherical (exp_2): X ~ N(0,I_2), Y = ||X||² + σε, sigma=0.2

## Architecture
- `src/models/cwae.py`: CWAE1, CWAE2, CWAE3 PyTorch modules + Discriminator
- `src/baselines/lrenkf.py`: LREnKF conditional sampler
- `src/metrics/wasserstein.py`: W2 computation wrapper around POT
- `src/metrics/sir.py`: Sampling Importance Resampling for reference posteriors
- `data/generators.py`: Synthetic data generators for all three experiments
- `exp/exp1_manifold.py`: Experiment 1 runner
- `exp/exp2_spherical.py`: Experiment 2 runner
- `exp/exp3_flow.py`: Experiment 3 runner
- `exp/run_all.py`: Master runner for all experiments

## Hyperparameters (defaults, tunable via Optuna)
- d_Z: 4 (latent noise dimension)
- lambda (latent loss weight): 1.0
- hidden_dim: 128
- lr: 1e-3
- batch_size: 256
- epochs: 200 (exp_1/exp_2), 100 (exp_3)

## Testing
- `pytest tests/ -v` runs all unit + integration tests
- Tests do NOT require GPU; CPU-only mode is supported
- No live API calls; all data is synthetically generated

## Implementation Details

### data/generators.py
- `generate_manifold_data(N, d_U, seed)`: d_X=5*d_U, d_Y=2*d_U; psi=[tanh(xi), tanh(xi²-0.5), sin(xi), cos(xi)]; h(t)=t³; obs noise 0.4
- `generate_spherical_data(N, d_X, sigma, seed)`: Y=‖X‖²+σε, shape (N,1)
- `generate_flow_data(N, d_X=4608, gamma, sigma, seed)`: 48×48 grid, Kármán vortex via phase-modulated u_base; X_clean has 0.01 snapshot noise; returns (Y, X, X_clean)
- `get_obs_indices(grid_size=48, n_obs=9)`: 9×9 evenly-spaced pixels from u_x channel (first 2304 elements); indices via `np.linspace(...).astype(int)`

### src/models/cwae.py
- `MLP(in_dim, out_dim, hidden_dim=128, n_layers=3)`: n_layers total Linear layers, ReLU between hidden layers, no output activation
- `Discriminator(in_dim, hidden_dim, n_layers)`: same structure but LeakyReLU(0.2); `forward(z, u)` concatenates internally; outputs raw logit
- Named wrappers: `Encoder_Y`, `Decoder_Y`, `Encoder_X_joint`, `Encoder_X_cond`, `Decoder_X_joint`, `Decoder_X_cond`
- All CWAE variants store `d_Z` and `d_U` as attributes; `encode()` returns `(z_hat, u_hat, y_hat, x_hat)`
- CWAE1: enc_x takes raw (y,x); CWAE2: enc_x takes (z_hat,x), dec_x takes (y_hat,u); CWAE3: enc_x takes (z_hat,x), dec_x takes (z_hat,u)

### src/utils/trainer.py
- GAN training: one D step then one G step per batch
- Discriminator uses `z_hat.detach()` to prevent encoder gradients flowing into D update
- Generator loss = recon_loss + lambda_lat * BCE(D(z_hat,u_hat), 1) (non-saturating)
- Discriminator loss = BCE(D(z_hat.detach(),u_hat.detach()), 0) + BCE(D(z_prior,u_prior), 1)
- Uses `BCEWithLogitsLoss` throughout (discriminator outputs raw logits)
- `generate_samples` handles 1-D or 2-D y_query, returns numpy (n_samples, d_X)

## Module Interfaces (assumed by exp runners)

### `data/generators.py`
```python
generate_manifold_data(n: int, d_U: int, seed: int) -> tuple[np.ndarray, np.ndarray]
    # returns (Y_train, X_train): Y shape (n, 2*d_U), X shape (n, 5*d_U)

generate_spherical_data(n: int, d_X: int, sigma_obs: float, seed: int) -> tuple[np.ndarray, np.ndarray]
    # returns (Y_train, X_train): Y shape (n, 1), X shape (n, d_X=2)
```

### `src/utils/trainer.py`
```python
train_cwae(model_class, Y_train, X_train, d_U, d_Z, hidden_dim, epochs,
           batch_size, lambda_lat, seed) -> torch.nn.Module
    # model_class: one of CWAE1, CWAE2, CWAE3
    # returned model has .generate(y_tensor, u_samples) -> x_tensor
    #   y_tensor:  (N, d_Y) float32 torch tensor
    #   u_samples: (N, d_U) float32 torch tensor (generator noise)
    #   returns:   (N, d_X) float32 torch tensor
```

### `src/baselines/lrenkf.py`
```python
class LREnKF:
    def fit(self, Y_train: np.ndarray, X_train: np.ndarray) -> None: ...
    def sample(self, y_query: np.ndarray, n_samples: int,
               X_prior: np.ndarray, obs_noise_std: float) -> np.ndarray:
        # y_query:  (1, d_Y) or (d_Y,) numpy array
        # X_prior:  (N, d_X) prior ensemble; for manifold use X_train
        # returns:  (n_samples, d_X) numpy array
        # NOTE: Y = h(X) + noise already in training pairs; h NOT re-applied here
```

### `src/metrics/wasserstein.py`
```python
compute_w2(X_a: np.ndarray, X_b: np.ndarray, reg: float = 0.05) -> float
    # Entropic W2 between empirical distributions; uses POT under the hood
```

### `src/metrics/sir.py`
```python
sir_reference_posterior(y_query: np.ndarray, n_particles: int, d_U: int,
                        sigma_obs: float, obs_fn: Callable, seed: int) -> np.ndarray
    # obs_fn(x: np.ndarray) -> np.ndarray: maps (N, d_X) → (N, d_Y)
    # For manifold: obs_fn = lambda x: x[:, :d_Y]**3
    # Returns resampled particles of shape (n_particles, d_X)

sir_reference_posterior_spherical(y_val: float, n_particles: int, d_X: int,
                                  sigma_obs: float, seed: int) -> np.ndarray
    # For h(x)=sum(x**2) spherical model
    # Returns resampled particles of shape (n_particles, d_X)
```

## Known Approximations
1. ψ (nonlinear embedding) uses tanh-based smooth map, not from paper repository
2. LREnKF rank parameter r=5 by default
3. Physics penalties for exp_3 use finite-difference divergence and Laplacian smoothness

## Exp3 Implementation Details (exp/exp3_flow.py)
- `divergence_penalty(x_hat_batch, grid_size=48)`: reshapes (B,4608)->(B,2,48,48), forward diff du_x/dx + du_y/dy over common (47×47) region, returns sum of squares
- `smoothness_penalty(x_hat_batch, grid_size=48)`: Laplacian via second-order finite diff on inner (46×46) region for both velocity components
- `train_cwae_flow(...)`: full WAE-GAN loop with two Adam optimisers; separates gen_params (names not containing 'discriminator') from disc_params; loss = recon(MSE x+y) + lambda_lat*gan + gamma_phys*div + sigma_phys*smooth
- `run_figure_experiment_flow(seed=0)`: 500 snapshots, 400/100 split, trains 3 CWAEs + LREnKF, generates 1000 samples, 4-row 4-col GridSpec figure → results/exp3_figure.png, returns dict of rMSE for phi=X and phi=X^2
- `run_table_experiment_flow()`: N_SEEDS=10, 10 test snapshots per seed, 5000 samples in batches of 500 (incremental mean), saves results/exp3_table.csv
- `_batch_mean(model, y_query, n_total, batch_size=500, ...)`: accumulates sum and sum-of-squares incrementally to avoid OOM for 4608-dim fields

## Test Suite (tests/)
- `conftest.py`: inserts project root into sys.path
- `test_data_generators.py`: shape/NaN/reproducibility tests for generate_manifold_data, generate_spherical_data, generate_flow_data, get_obs_indices
- `test_cwae_models.py`: forward shapes (B,D_Z), (B,D_U), (B,D_Y), (B,D_X); generate() shapes; discriminator output shape (B,1); gradient checks for all three model variants
- `test_metrics.py`: wasserstein2(X,Y,reg=0.1) — identical≈0, separated>5, nonneg, symmetry; relative_mse — zero for identical, known value, nonneg
- `test_lrenkf.py`: fit+sample shapes, no-NaN, mean-shift toward y_high, single sample
- `test_trainer.py`: train_cwae runs for 3 epochs, generate_samples shape + no-NaN + variability

## Interface Contracts (used in exp3_flow.py)
- `generate_samples(model, y_query_np, n_samples, d_U, device)` → np.ndarray (n_samples, d_X)
- `LREnKF.sample(y_query_np, n_samples, X_prior_ensemble, obs_noise_std=...)` → np.ndarray (n_samples, d_X)
- `generate_flow_data(N, gamma, sigma, seed)` → (Y, X, X_clean) all numpy; Y:(N,81), X:(N,4608), X_clean:(N,4608)
- `get_obs_indices(grid_size=48, n_obs=9)` → list of 81 flat indices into 48×48 grid
- `relative_mse(x_pred, x_true)` → ||x_pred-x_true||² / ||x_true||²
- `set_seed(seed)` → sets numpy + torch seeds for reproducibility
