"""Experiment 3: Flow field reconstruction using CWAE vs LREnKF."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.generators import generate_flow_data, get_obs_indices
from src.models.cwae import CWAE1, CWAE2, CWAE3
from src.baselines.lrenkf import LREnKF
from src.utils.trainer import generate_samples
from src.utils.common import set_seed, relative_mse

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_SNAPSHOTS = 300           # reduced from 500 for runtime
N_TEST_FIG = 500            # reduced from 1000
N_TEST_TABLE = 1000         # reduced from 5000
GAMMA_FIG = 0.0
SIGMA_FIG = 0.01
GAMMA_TABLE = 0.1
SIGMA_TABLE = 0.2
D_X = 4608       # 2 * 48 * 48
D_U = 4
D_Z = 4
HIDDEN_DIM = 128            # reduced from 256 for runtime
EPOCHS = 30                 # reduced from 100
BATCH_SIZE = 64             # reduced from 128
LAMBDA_LAT = 0.1
N_SEEDS = 3                 # reduced from 10 for runtime

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


# ---------------------------------------------------------------------------
# Physics penalties
# ---------------------------------------------------------------------------

def divergence_penalty(x_hat_batch, grid_size=48):
    """Penalize divergence of the 2-D velocity field.

    Args:
        x_hat_batch: (B, 4608) tensor
        grid_size: spatial resolution (default 48)
    Returns:
        Scalar tensor: sum of squared divergence values
    """
    B = x_hat_batch.shape[0]
    field = x_hat_batch.reshape(B, 2, grid_size, grid_size)
    u_x = field[:, 0]  # (B, H, W)
    u_y = field[:, 1]  # (B, H, W)

    # Finite-difference first derivatives
    du_x_dx = u_x[:, :, 1:] - u_x[:, :, :-1]   # (B, H, W-1)
    du_y_dy = u_y[:, 1:, :] - u_y[:, :-1, :]   # (B, H-1, W)

    # Restrict to common interior region (H-1, W-1)
    div = du_x_dx[:, :grid_size - 1, :] + du_y_dy[:, :, :grid_size - 1]
    return (div ** 2).sum()


def smoothness_penalty(x_hat_batch, grid_size=48):
    """Penalize non-smoothness via the Laplacian of the velocity field.

    Args:
        x_hat_batch: (B, 4608) tensor
        grid_size: spatial resolution (default 48)
    Returns:
        Scalar tensor: sum of squared Laplacian values
    """
    B = x_hat_batch.shape[0]
    field = x_hat_batch.reshape(B, 2, grid_size, grid_size)
    penalty = torch.zeros(1, device=x_hat_batch.device, dtype=x_hat_batch.dtype).squeeze()

    for c in range(2):
        u = field[:, c]  # (B, H, W)
        # Second-order finite differences
        u_xx = u[:, :, 2:] - 2.0 * u[:, :, 1:-1] + u[:, :, :-2]   # (B, H, W-2)
        u_yy = u[:, 2:, :] - 2.0 * u[:, 1:-1, :] + u[:, :-2, :]   # (B, H-2, W)
        # Laplacian on inner (H-2, W-2) region
        lap = u_xx[:, 1:-1, :] + u_yy[:, :, 1:-1]
        penalty = penalty + (lap ** 2).sum()

    return penalty


# ---------------------------------------------------------------------------
# Physics-augmented trainer
# ---------------------------------------------------------------------------

def train_cwae_flow(model, Y_train, X_train, d_Z, d_U, gamma_phys=0.01,
                    sigma_phys=0.001, epochs=100, batch_size=128,
                    lr=5e-4, lambda_lat=0.1, device='cpu'):
    """Train a CWAE with additional divergence and smoothness physics penalties.

    Identical to the standard WAE-GAN loop except the generator loss becomes:
        total_loss = recon_loss + lambda_lat * gan_loss
                     + gamma_phys * div_penalty + sigma_phys * smooth_penalty

    Args:
        model: CWAE1 / CWAE2 / CWAE3 instance
        Y_train: (N, d_Y) numpy array of observations
        X_train: (N, d_X) numpy array of flow fields
        d_Z: noise latent dimension
        d_U: state latent dimension
        gamma_phys: weight for divergence penalty
        sigma_phys: weight for smoothness penalty
        epochs: number of training epochs
        batch_size: mini-batch size
        lr: learning rate for both optimisers
        lambda_lat: weight for adversarial latent matching loss
        device: torch device string

    Returns:
        Trained model (in eval mode).
    """
    model = model.to(device)

    Y_t = torch.tensor(Y_train, dtype=torch.float32)
    X_t = torch.tensor(X_train, dtype=torch.float32)

    loader = DataLoader(TensorDataset(Y_t, X_t),
                        batch_size=batch_size, shuffle=True, drop_last=True)

    # Separate encoder/decoder parameters from discriminator
    gen_params = [p for n, p in model.named_parameters()
                  if 'discriminator' not in n]
    disc_params = list(model.discriminator.parameters())

    gen_opt = torch.optim.Adam(gen_params, lr=lr, betas=(0.5, 0.999))
    disc_opt = torch.optim.Adam(disc_params, lr=lr, betas=(0.5, 0.999))

    model.train()
    for _ in range(epochs):
        for y_b, x_b in loader:
            y_b = y_b.to(device)
            x_b = x_b.to(device)
            B = y_b.size(0)

            # ---- Discriminator update ----
            with torch.no_grad():
                z_hat, u_hat, _, _ = model(y_b, x_b)

            z_prior = torch.randn(B, d_Z, device=device)
            u_prior = torch.randn(B, d_U, device=device)

            real_logit = model.discriminator(z_prior, u_prior)
            fake_logit = model.discriminator(z_hat, u_hat)

            disc_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(real_logit, torch.ones_like(real_logit))
                + F.binary_cross_entropy_with_logits(fake_logit, torch.zeros_like(fake_logit))
            )

            disc_opt.zero_grad()
            disc_loss.backward()
            disc_opt.step()

            # ---- Generator / encoder / decoder update ----
            z_hat, u_hat, y_hat, x_hat = model(y_b, x_b)

            fake_logit = model.discriminator(z_hat, u_hat)

            recon_loss = F.mse_loss(x_hat, x_b) + F.mse_loss(y_hat, y_b)
            gan_loss = F.binary_cross_entropy_with_logits(
                fake_logit, torch.ones_like(fake_logit))
            div_pen = divergence_penalty(x_hat)
            smooth_pen = smoothness_penalty(x_hat)

            total_loss = (recon_loss
                          + lambda_lat * gan_loss
                          + gamma_phys * div_pen
                          + sigma_phys * smooth_pen)

            gen_opt.zero_grad()
            total_loss.backward()
            gen_opt.step()

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_models(d_Y):
    """Instantiate CWAE1, CWAE2, CWAE3 for the flow problem."""
    kwargs = dict(d_Y=d_Y, d_X=D_X, d_Z=D_Z, d_U=D_U, hidden_dim=HIDDEN_DIM)
    return CWAE1(**kwargs), CWAE2(**kwargs), CWAE3(**kwargs)


def _batch_mean(model, y_query, n_total, batch_size=500, d_U=D_U, device='cpu'):
    """Generate *n_total* samples in batches and return the running sum and
    sum-of-squares, both divided by n_total (i.e., the means)."""
    acc_sum = None
    acc_sum_sq = None
    generated = 0
    while generated < n_total:
        cur = min(batch_size, n_total - generated)
        batch = generate_samples(model, y_query, n_samples=cur,
                                 d_U=d_U, device=device)  # (cur, D_X)
        if acc_sum is None:
            acc_sum = batch.sum(axis=0)
            acc_sum_sq = (batch ** 2).sum(axis=0)
        else:
            acc_sum += batch.sum(axis=0)
            acc_sum_sq += (batch ** 2).sum(axis=0)
        generated += cur
    return acc_sum / n_total, acc_sum_sq / n_total


def _field_ux(x_flat, grid_size=48):
    """Return the u_x component of a flat state vector as a 2-D array."""
    return x_flat.reshape(2, grid_size, grid_size)[0]


# ---------------------------------------------------------------------------
# Figure experiment
# ---------------------------------------------------------------------------

def run_figure_experiment_flow(seed=0):
    """Train models on flow data and produce a visualisation figure.

    Returns:
        dict with relative-MSE for phi(X)=X and phi(X)=X^2 for all methods.
    """
    set_seed(seed)
    device = 'cpu'

    # --- Data ---
    Y, X, _ = generate_flow_data(N_SNAPSHOTS, gamma=GAMMA_FIG,
                                  sigma=SIGMA_FIG, seed=seed)
    n_train = int(0.8 * len(Y))
    Y_train, X_train = Y[:n_train], X[:n_train]
    Y_test, X_test = Y[n_train:], X[n_train:]

    d_Y = Y.shape[1]

    # --- Train CWAE models ---
    cwae1, cwae2, cwae3 = _build_models(d_Y)

    phys_kwargs = dict(d_Z=D_Z, d_U=D_U, gamma_phys=0.01, sigma_phys=0.001,
                       epochs=EPOCHS, batch_size=BATCH_SIZE,
                       lr=5e-4, lambda_lat=LAMBDA_LAT, device=device)

    cwae1 = train_cwae_flow(cwae1, Y_train, X_train, **phys_kwargs)
    cwae2 = train_cwae_flow(cwae2, Y_train, X_train, **phys_kwargs)
    cwae3 = train_cwae_flow(cwae3, Y_train, X_train, **phys_kwargs)

    # --- Fit LREnKF ---
    lrenkf = LREnKF(rank=5)
    lrenkf.fit(Y_train, X_train)

    # --- Query point ---
    x_true = X_test[0]       # (D_X,)
    y_query = Y_test[0]      # (d_Y,)

    # --- Generate samples ---
    samples_c1 = generate_samples(cwae1, y_query, n_samples=N_TEST_FIG,
                                   d_U=D_U, device=device)     # (N, D_X)
    samples_c2 = generate_samples(cwae2, y_query, n_samples=N_TEST_FIG,
                                   d_U=D_U, device=device)
    samples_c3 = generate_samples(cwae3, y_query, n_samples=N_TEST_FIG,
                                   d_U=D_U, device=device)
    samples_lr = lrenkf.sample(y_query, n_samples=N_TEST_FIG,
                                X_prior_ensemble=X_train)

    # --- Figure ---
    os.makedirs(RESULTS_DIR, exist_ok=True)

    grid_size = 48
    obs_idx = get_obs_indices(grid_size=grid_size, n_obs=9)
    obs_rows = np.array(obs_idx) // grid_size
    obs_cols = np.array(obs_idx) % grid_size

    x_true_field = x_true.reshape(2, grid_size, grid_size)
    vmin, vmax = x_true_field.min(), x_true_field.max()

    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(4, 4, hspace=0.45, wspace=0.35)

    # Row 0: ground-truth u_x, u_y; observation locations
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(x_true_field[0], cmap='RdBu', vmin=vmin, vmax=vmax)
    ax.set_title('True $u_x$')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(x_true_field[1], cmap='RdBu', vmin=vmin, vmax=vmax)
    ax.set_title('True $u_y$')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Row 1: observation locations
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(obs_cols, obs_rows, s=15, c='k', marker='x')
    ax.set_xlim(-1, grid_size)
    ax.set_ylim(grid_size, -1)
    ax.set_title('Observation locations')
    ax.set_aspect('equal')

    for j in range(1, 4):
        fig.add_subplot(gs[1, j]).axis('off')

    # Row 2: mean reconstructed u_x from each method
    method_names = ['CWAE1', 'CWAE2', 'CWAE3', 'LREnKF']
    all_samples = [samples_c1, samples_c2, samples_c3, samples_lr]
    for j, (name, samps) in enumerate(zip(method_names, all_samples)):
        mean_ux = _field_ux(samps.mean(axis=0), grid_size)
        ax = fig.add_subplot(gs[2, j])
        im = ax.imshow(mean_ux, cmap='RdBu', vmin=vmin, vmax=vmax)
        ax.set_title(f'{name} mean $u_x$')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

    # Row 3: four individual samples from CWAE3
    for j in range(4):
        sample_ux = _field_ux(samples_c3[j], grid_size)
        ax = fig.add_subplot(gs[3, j])
        im = ax.imshow(sample_ux, cmap='RdBu', vmin=vmin, vmax=vmax)
        ax.set_title(f'CWAE3 sample {j + 1}')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

    fig.savefig(os.path.join(RESULTS_DIR, 'exp3_figure.png'), dpi=120,
                bbox_inches='tight')
    plt.close(fig)
    print('Figure saved to results/exp3_figure.png')

    # --- Metrics ---
    results = {}
    for name, samps in zip(method_names, all_samples):
        mean_x = samps.mean(axis=0)
        mean_x2 = (samps ** 2).mean(axis=0)
        results[name] = {
            'phi_X':  relative_mse(mean_x, x_true),
            'phi_X2': relative_mse(mean_x2, x_true ** 2),
        }

    return results


# ---------------------------------------------------------------------------
# Table experiment
# ---------------------------------------------------------------------------

def run_table_experiment_flow():
    """Run the multi-seed table experiment and save results to CSV.

    Returns:
        dict mapping method name -> {'phi_X': mean_rMSE, 'phi_X2': mean_rMSE}
    """
    method_names = ['CWAE1', 'CWAE2', 'CWAE3', 'LREnKF']
    # Accumulate per-seed averages
    seed_results = {n: {'phi_X': [], 'phi_X2': []} for n in method_names}

    device = 'cpu'
    n_test_snapshots = 10  # use first 10 test snapshots for speed

    for seed in range(N_SEEDS):
        set_seed(seed)
        print(f'[Table] seed={seed}')

        # --- Data ---
        Y, X, _ = generate_flow_data(N_SNAPSHOTS, gamma=GAMMA_TABLE,
                                      sigma=SIGMA_TABLE, seed=seed)
        n_train = int(0.8 * len(Y))
        Y_train, X_train = Y[:n_train], X[:n_train]
        Y_test, X_test = Y[n_train:], X[n_train:]
        d_Y = Y.shape[1]

        # --- Train models ---
        cwae1, cwae2, cwae3 = _build_models(d_Y)
        phys_kwargs = dict(d_Z=D_Z, d_U=D_U, gamma_phys=0.01, sigma_phys=0.001,
                           epochs=EPOCHS, batch_size=BATCH_SIZE,
                           lr=5e-4, lambda_lat=LAMBDA_LAT, device=device)
        cwae1 = train_cwae_flow(cwae1, Y_train, X_train, **phys_kwargs)
        cwae2 = train_cwae_flow(cwae2, Y_train, X_train, **phys_kwargs)
        cwae3 = train_cwae_flow(cwae3, Y_train, X_train, **phys_kwargs)

        lrenkf = LREnKF(rank=5)
        lrenkf.fit(Y_train, X_train)

        # --- Evaluate on first n_test_snapshots ---
        snap_results = {n: {'phi_X': [], 'phi_X2': []} for n in method_names}

        for t in range(min(n_test_snapshots, len(X_test))):
            x_true = X_test[t]
            y_query = Y_test[t]

            # CWAE methods — incremental batched generation
            for name, model in zip(['CWAE1', 'CWAE2', 'CWAE3'],
                                    [cwae1, cwae2, cwae3]):
                mean_x, mean_x2 = _batch_mean(
                    model, y_query, N_TEST_TABLE,
                    batch_size=500, d_U=D_U, device=device)
                snap_results[name]['phi_X'].append(relative_mse(mean_x, x_true))
                snap_results[name]['phi_X2'].append(
                    relative_mse(mean_x2, x_true ** 2))

            # LREnKF — generate all at once (linear operation)
            lr_samps = lrenkf.sample(y_query, n_samples=N_TEST_TABLE,
                                     X_prior_ensemble=X_train)
            lr_mean_x = lr_samps.mean(axis=0)
            lr_mean_x2 = (lr_samps ** 2).mean(axis=0)
            snap_results['LREnKF']['phi_X'].append(
                relative_mse(lr_mean_x, x_true))
            snap_results['LREnKF']['phi_X2'].append(
                relative_mse(lr_mean_x2, x_true ** 2))

        # Average over test snapshots
        for name in method_names:
            seed_results[name]['phi_X'].append(
                float(np.mean(snap_results[name]['phi_X'])))
            seed_results[name]['phi_X2'].append(
                float(np.mean(snap_results[name]['phi_X2'])))

    # Average over seeds
    final = {}
    for name in method_names:
        final[name] = {
            'phi_X':  float(np.mean(seed_results[name]['phi_X'])),
            'phi_X2': float(np.mean(seed_results[name]['phi_X2'])),
        }

    # --- Save CSV ---
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, 'exp3_table.csv')
    with open(csv_path, 'w') as f:
        f.write('Method,phi_X_rMSE,phi_X2_rMSE\n')
        for name in method_names:
            f.write(f"{name},{final[name]['phi_X']:.6f},"
                    f"{final[name]['phi_X2']:.6f}\n")

    print(f'\nExp3 Table (mean relative MSE over {N_SEEDS} seeds):')
    print(f"{'Method':<12} {'phi(X)':>12} {'phi(X^2)':>12}")
    print('-' * 38)
    for name in method_names:
        print(f"{name:<12} {final[name]['phi_X']:>12.6f} "
              f"{final[name]['phi_X2']:>12.6f}")
    print(f'\nTable saved to {csv_path}')

    # ── results/RESULTS.md ────────────────────────────────────────────────────
    md_path = os.path.join(RESULTS_DIR, 'RESULTS.md')
    with open(md_path, 'a') as fh:
        fh.write('\n## Experiment 3 — Flow Field Relative MSE\n\n')
        fh.write('| Method | phi(X) rMSE | phi(X²) rMSE |\n')
        fh.write('| --- | --- | --- |\n')
        for name in method_names:
            fh.write(f"| {name} | {final[name]['phi_X']:.6f} | "
                     f"{final[name]['phi_X2']:.6f} |\n")
    print(f'RESULTS.md updated → {md_path}')

    return final


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print('=== Experiment 3: Flow Field Reconstruction ===\n')

    print('--- Figure experiment ---')
    fig_results = run_figure_experiment_flow(seed=0)
    print('Figure results:')
    for method, vals in fig_results.items():
        print(f"  {method}: phi(X)={vals['phi_X']:.4f}, "
              f"phi(X^2)={vals['phi_X2']:.4f}")

    print('\n--- Table experiment ---')
    table_results = run_table_experiment_flow()
    print('Done.')
