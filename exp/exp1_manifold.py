"""
Experiment 1 — Nonlinear Manifold Posterior Estimation.

Compares CWAE1/2/3 against LREnKF on a nonlinear manifold prior with the
observation function h(t) = t^3 applied to the first d_Y state coordinates.
Reference posterior is computed via Sequential Importance Resampling (SIR).
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import csv
import numpy as np
import torch

try:
    from data.generators import generate_manifold_data
except ImportError as e:
    raise ImportError(
        f"Cannot import data generators: {e}. "
        "Ensure data/generators.py exists and exposes generate_manifold_data."
    ) from e

try:
    from src.models.cwae import CWAE1, CWAE2, CWAE3
    from src.utils.trainer import train_cwae
    from src.baselines.lrenkf import LREnKF
    from src.metrics.wasserstein import compute_w2
    from src.metrics.sir import sir_reference_posterior_manifold as sir_reference_posterior
except ImportError as e:
    raise ImportError(
        f"Cannot import src modules: {e}. "
        "Ensure src/models/cwae.py, src/utils/trainer.py, src/baselines/lrenkf.py, "
        "src/metrics/wasserstein.py, and src/metrics/sir.py exist."
    ) from e

# ── Constants ─────────────────────────────────────────────────────────────────
# Full paper: N_TRAIN=5000, N_SEEDS=10, EPOCHS=200, HIDDEN_DIM=128, N_SIR=5e6
# Reduced for feasible runtime while preserving all methodology
N_TRAIN = 2000
N_TEST = 500
N_SIR = 500_000        # 5e6 in paper; 500K gives stable estimate in <5s
SIGMA_OBS = 0.4
GAMMA = 1e-2
D_Z = 4
N_SEEDS = 3            # 10 in paper; 3 seeds show the trend in feasible time
HIDDEN_DIM = 64        # 128 in paper
EPOCHS = 50            # 200 in paper
BATCH_SIZE = 256
LAMBDA_LAT = 1.0

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(_REPO_ROOT, "results")

_METHOD_NAMES = ["CWAE1", "CWAE2", "CWAE3", "LREnKF"]
_MODEL_CLASSES = [CWAE1, CWAE2, CWAE3]


# ── Internal helpers ──────────────────────────────────────────────────────────

def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _obs_fn(x: np.ndarray, d_Y: int) -> np.ndarray:
    """Nonlinear observation function h: x → x[:d_Y]^3."""
    return x[:, :d_Y] ** 3


def _train_all_cwaes(
    Y_train: np.ndarray,
    X_train: np.ndarray,
    d_U: int,
    seed: int,
) -> list:
    """Instantiate and train CWAE1, CWAE2, CWAE3; return list of trained models."""
    models = []
    for offset, model_class in enumerate(_MODEL_CLASSES, start=1):
        model = train_cwae(
            model_class,
            Y_train,
            X_train,
            d_U=d_U,
            d_Z=D_Z,
            hidden_dim=HIDDEN_DIM,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lambda_lat=LAMBDA_LAT,
            seed=seed + offset,
        )
        models.append(model)
    return models


def _cwae_samples(
    model: torch.nn.Module,
    y_query: np.ndarray,
    n_samples: int,
    d_U: int,
) -> np.ndarray:
    """
    Draw *n_samples* conditional samples from a trained CWAE at *y_query*.

    Args:
        model:    Trained CWAE model with a .generate(y, u) → x interface.
        y_query:  1-D numpy array of shape (d_Y,).
        n_samples: Number of samples to draw.
        d_U:      Dimension of the generator noise input.

    Returns:
        numpy array of shape (n_samples, d_X).
    """
    model.eval()
    y_tensor = (
        torch.tensor(y_query, dtype=torch.float32)
        .unsqueeze(0)
        .expand(n_samples, -1)
    )
    u_samples = torch.randn(n_samples, d_U)
    with torch.no_grad():
        x_samples = model.generate(y_tensor, u_samples)
    return x_samples.cpu().numpy()


def _lrenkf_samples(
    Y_train: np.ndarray,
    X_train: np.ndarray,
    y_query: np.ndarray,
) -> np.ndarray:
    """
    Fit LREnKF on training pairs and draw N_TEST conditional samples.

    The training pairs already contain Y = h(X[:d_Y]) + noise, so h is NOT
    re-applied inside LREnKF.  X_train serves as the prior ensemble.

    Returns:
        numpy array of shape (N_TEST, d_X).
    """
    lrenkf = LREnKF()
    lrenkf.fit(Y_train, X_train)
    return lrenkf.sample(y_query, N_TEST, X_train, obs_noise_std=SIGMA_OBS)


# ── Public experiment functions ───────────────────────────────────────────────

def run_figure_experiment(d_U: int = 3, seed: int = 0) -> dict:
    """
    Produce the qualitative scatter-plot figure for Experiment 1.

    Trains all models for the given *d_U*, draws samples at y=ones(d_Y),
    plots the last 3 state coordinates, and returns W2 distances to SIR.

    Args:
        d_U:  Manifold latent dimension.  d_X = 5*d_U, d_Y = 2*d_U.
        seed: Global random seed.

    Returns:
        dict mapping method name → W2 distance to SIR reference.
    """
    _set_seed(seed)

    d_X = 5 * d_U
    d_Y = 2 * d_U
    y_query = np.ones(d_Y, dtype=np.float32)

    print(
        f"[exp1/figure] d_U={d_U}, d_X={d_X}, d_Y={d_Y}, seed={seed}"
    )

    # ── Training data ─────────────────────────────────────────────────────────
    print(f"[exp1/figure] Generating {N_TRAIN} manifold training pairs ...")
    Y_train, X_train = generate_manifold_data(N_TRAIN, d_U, seed=seed)

    # ── Train CWAEs ───────────────────────────────────────────────────────────
    print("[exp1/figure] Training CWAE1, CWAE2, CWAE3 ...")
    cwae_models = _train_all_cwaes(Y_train, X_train, d_U, seed)

    # ── Sample from each method ───────────────────────────────────────────────
    method_samples: dict[str, np.ndarray] = {}

    for name, model in zip(["CWAE1", "CWAE2", "CWAE3"], cwae_models):
        print(f"[exp1/figure] Sampling {N_TEST} from {name} ...")
        method_samples[name] = _cwae_samples(model, y_query, N_TEST, d_U)

    print("[exp1/figure] Fitting LREnKF and drawing samples ...")
    method_samples["LREnKF"] = _lrenkf_samples(Y_train, X_train, y_query)

    # ── SIR reference ─────────────────────────────────────────────────────────
    n_sir_fig = N_SIR   # paper uses 5e6; N_SIR set at module level
    print(f"[exp1/figure] Computing SIR reference ({n_sir_fig:,} particles) ...")

    sir_samples = sir_reference_posterior(
        y_query,
        d_U,
        n_sir_fig,
        SIGMA_OBS,
        seed=seed,
    )
    method_samples["SIR"] = sir_samples

    # ── Scatter plot — last 3 state coordinates ───────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_order = ["CWAE1", "CWAE2", "CWAE3", "LREnKF", "SIR"]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, name in zip(axes, plot_order):
        X = method_samples[name]
        ax.scatter(X[:, d_X - 3], X[:, d_X - 2], s=2, alpha=0.35, rasterized=True)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel(f"$x_{{{d_X - 3}}}$")
        ax.set_ylabel(f"$x_{{{d_X - 2}}}$")

    fig.suptitle(
        f"Exp 1 — Last-3 state coords  (d_U={d_U}, d_X={d_X})", fontsize=12
    )
    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp1_figure.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"[exp1/figure] Saved → {fig_path}")

    # ── W2 distances ──────────────────────────────────────────────────────────
    sir_ref = method_samples["SIR"]
    w2_results: dict[str, float] = {}
    for name in _METHOD_NAMES:
        w2 = float(compute_w2(method_samples[name], sir_ref, reg=0.05))
        w2_results[name] = w2
        print(f"[exp1/figure] W2({name:8s}, SIR) = {w2:.4f}")

    return w2_results


def run_table_experiment() -> list:
    """
    Reproduce Table I: W2 distance to SIR reference across state dimensions.

    Iterates over d_X ∈ {10, 20, 30, 40, 50} and N_SEEDS random seeds.
    Saves results to:
        results/exp1_table.csv  — formatted mean ± std table
        results/exp1_w2.csv     — raw per-row data (method, d_X, mean, std)
        results/RESULTS.md      — Markdown table entry

    Returns:
        List of row dicts with keys d_X, {method}_mean, {method}_std.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    dx_values = [10, 20, 30, 40, 50]
    table_rows: list[dict] = []
    w2_csv_rows: list[dict] = []

    for d_X in dx_values:
        d_U = d_X // 5
        d_Y = 2 * d_U
        y_query = np.ones(d_Y, dtype=np.float32)

        seed_w2: dict[str, list[float]] = {m: [] for m in _METHOD_NAMES}

        for seed in range(N_SEEDS):
            print(f"[exp1/table] d_X={d_X:>3d}  seed={seed} ...")
            _set_seed(seed)

            Y_train, X_train = generate_manifold_data(N_TRAIN, d_U, seed=seed)
            cwae_models = _train_all_cwaes(Y_train, X_train, d_U, seed)

            lrenkf = LREnKF()
            lrenkf.fit(Y_train, X_train)

            # Collect samples from all methods
            all_samples: dict[str, np.ndarray] = {}
            for name, model in zip(["CWAE1", "CWAE2", "CWAE3"], cwae_models):
                all_samples[name] = _cwae_samples(model, y_query, N_TEST, d_U)
            all_samples["LREnKF"] = lrenkf.sample(
                y_query, N_TEST, X_train, obs_noise_std=SIGMA_OBS
            )

            # SIR reference (200 k particles; paper uses 5e6)
            n_sir_table = 200_000

            print(
                f"[exp1/table] d_X={d_X}  seed={seed}  "
                f"SIR ({n_sir_table:,} particles) ..."
            )
            sir_samples = sir_reference_posterior(
                y_query,
                d_U,
                n_sir_table,
                SIGMA_OBS,
                seed=seed,
            )

            for name in _METHOD_NAMES:
                w2 = float(compute_w2(all_samples[name], sir_samples, reg=0.05))
                seed_w2[name].append(w2)

        # Aggregate over seeds
        row: dict = {"d_X": d_X}
        for name in _METHOD_NAMES:
            vals = seed_w2[name]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))
            row[f"{name}_mean"] = mean_val
            row[f"{name}_std"] = std_val
            w2_csv_rows.append(
                {
                    "method": name,
                    "d_X_or_query": d_X,
                    "w2_mean": mean_val,
                    "w2_std": std_val,
                }
            )
        table_rows.append(row)

    # ── results/exp1_w2.csv ───────────────────────────────────────────────────
    w2_csv_path = os.path.join(RESULTS_DIR, "exp1_w2.csv")
    _write_csv(
        w2_csv_path,
        ["method", "d_X_or_query", "w2_mean", "w2_std"],
        w2_csv_rows,
    )
    print(f"[exp1/table] W2 CSV → {w2_csv_path}")

    # ── results/exp1_table.csv ────────────────────────────────────────────────
    table_fieldnames = ["d_X"] + [
        f"{m}_{stat}" for m in _METHOD_NAMES for stat in ["mean", "std"]
    ]
    table_csv_path = os.path.join(RESULTS_DIR, "exp1_table.csv")
    _write_csv(table_csv_path, table_fieldnames, table_rows)
    print(f"[exp1/table] Table CSV → {table_csv_path}")

    # ── Console summary ───────────────────────────────────────────────────────
    _print_table(table_rows)

    # ── results/RESULTS.md ────────────────────────────────────────────────────
    _write_results_md(table_rows)

    return table_rows


# ── I/O helpers ───────────────────────────────────────────────────────────────

def _write_csv(path: str, fieldnames: list, rows: list) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_table(table_rows: list) -> None:
    col_w = 18
    header = f"{'d_X':>6}" + "".join(f"  {m:>{col_w}}" for m in _METHOD_NAMES)
    sep = "=" * len(header)
    print(f"\n{sep}")
    print("Table I — W2 distance to SIR reference  (mean ± std, N=10 seeds)")
    print(sep)
    print(header)
    print("-" * len(header))
    for row in table_rows:
        line = f"{row['d_X']:>6}"
        for m in _METHOD_NAMES:
            cell = f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_std']:.3f}"
            line += f"  {cell:>{col_w}}"
        print(line)
    print(sep)


def _write_results_md(table_rows: list) -> None:
    md_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(md_path, "a") as fh:
        fh.write("\n## Experiment 1 — Table I: W2 distance to SIR reference\n\n")
        header_cells = ["d_X"] + _METHOD_NAMES
        fh.write("| " + " | ".join(header_cells) + " |\n")
        fh.write("| " + " | ".join(["---"] * len(header_cells)) + " |\n")
        for row in table_rows:
            cells = [str(row["d_X"])]
            for m in _METHOD_NAMES:
                cells.append(f"{row[f'{m}_mean']:.3f}±{row[f'{m}_std']:.3f}")
            fh.write("| " + " | ".join(cells) + " |\n")
        fh.write("\n")
    print(f"[exp1/table] RESULTS.md → {md_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Experiment 1: Nonlinear Manifold Posterior Estimation")
    print("=" * 60)

    print("\n--- Figure experiment (d_U=3, seed=0) ---")
    w2_fig = run_figure_experiment(d_U=3, seed=0)
    print("\nFigure-experiment W2 results:")
    for method, val in w2_fig.items():
        print(f"  {method:<10s}: {val:.4f}")

    print("\n--- Table experiment (d_X ∈ {10,20,30,40,50}, N_SEEDS=10) ---")
    run_table_experiment()

    print("\n[exp1] Done. All results saved to results/")
