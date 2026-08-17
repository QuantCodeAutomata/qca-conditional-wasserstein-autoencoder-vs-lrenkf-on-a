"""
Experiment 2 — Spherical Posterior Estimation.

State X ∈ R^2 lies near the circle of radius sqrt(y) under observation
h(x) = ||x||^2 + noise.  Compares CWAE1/2/3 and LREnKF against a SIR
reference posterior for query observations y ∈ {1.0, 2.0}.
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
    from data.generators import generate_spherical_data
except ImportError as e:
    raise ImportError(
        f"Cannot import data generators: {e}. "
        "Ensure data/generators.py exists and exposes generate_spherical_data."
    ) from e

try:
    from src.models.cwae import CWAE1, CWAE2, CWAE3
    from src.utils.trainer import train_cwae
    from src.baselines.lrenkf import LREnKF
    from src.metrics.wasserstein import compute_w2
    from src.metrics.sir import sir_reference_posterior_spherical
except ImportError as e:
    raise ImportError(
        f"Cannot import src modules: {e}. "
        "Ensure src/models/cwae.py, src/utils/trainer.py, src/baselines/lrenkf.py, "
        "src/metrics/wasserstein.py, and src/metrics/sir.py exist."
    ) from e

# ── Constants ─────────────────────────────────────────────────────────────────
N_TRAIN = 5000
N_TEST = 1000
D_X = 2
D_U = 1           # generator noise input dimension
D_Z = 2           # encoder latent dimension
SIGMA_OBS = 0.2
HIDDEN_DIM = 64
EPOCHS = 300
BATCH_SIZE = 256
LAMBDA_LAT = 1.0
QUERY_VALUES = [1.0, 2.0]

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(_REPO_ROOT, "results")

_CWAE_NAMES = ["CWAE1", "CWAE2", "CWAE3"]
_METHOD_NAMES = _CWAE_NAMES + ["LREnKF"]
_MODEL_CLASSES = [CWAE1, CWAE2, CWAE3]

# Number of SIR particles used per query point
_N_SIR = 100_000


# ── Internal helpers ──────────────────────────────────────────────────────────

def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_all_cwaes(
    Y_train: np.ndarray,
    X_train: np.ndarray,
    seed: int,
) -> list:
    """Train CWAE1, CWAE2, CWAE3 for the spherical experiment.

    Y_train: (N, 1), X_train: (N, D_X=2).
    Returns list of three trained model objects.
    """
    models = []
    for offset, model_class in enumerate(_MODEL_CLASSES, start=1):
        model = train_cwae(
            model_class,
            Y_train,
            X_train,
            d_U=D_U,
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
) -> np.ndarray:
    """
    Draw *n_samples* conditional samples from a trained CWAE at *y_query*.

    Args:
        model:    Trained CWAE with a .generate(y, u) → x interface.
        y_query:  numpy array of shape (1, d_Y) = (1, 1).
        n_samples: Number of samples to draw.

    Returns:
        numpy array of shape (n_samples, D_X=2).
    """
    model.eval()
    y_tensor = (
        torch.tensor(y_query, dtype=torch.float32)
        .expand(n_samples, -1)
    )
    u_samples = torch.randn(n_samples, D_U)
    with torch.no_grad():
        x_samples = model.generate(y_tensor, u_samples)
    return x_samples.cpu().numpy()


def _draw_circle(ax: plt.Axes, radius: float, n_pts: int = 400) -> None:
    """Overlay a dashed circle of given *radius* on *ax*."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    ax.plot(
        radius * np.cos(theta),
        radius * np.sin(theta),
        color="crimson",
        linewidth=1.5,
        linestyle="--",
        label=f"$r = \\sqrt{{{radius**2:.0f}}}$",
    )


# ── Public experiment function ────────────────────────────────────────────────

def run_spherical_experiment(seed: int = 0) -> dict:
    """
    Run the full spherical posterior experiment.

    Trains all models once, then evaluates at each y in QUERY_VALUES.
    Produces:
        results/exp2_figure.png   — 2×5 scatter-plot grid
        results/exp2_w2.csv       — W2 distances (method, query, mean, std)

    Args:
        seed: Global random seed.

    Returns:
        Nested dict: {method_name: {y_val: w2_distance}}.
    """
    _set_seed(seed)

    # ── Training data ─────────────────────────────────────────────────────────
    print(f"[exp2] Generating {N_TRAIN} spherical training pairs (seed={seed}) ...")
    Y_train, X_train = generate_spherical_data(N_TRAIN, D_X, SIGMA_OBS, seed)
    # Y_train: (N, 1),  X_train: (N, D_X=2)

    d_Y = Y_train.shape[1]
    assert d_Y == 1, (
        f"Expected d_Y=1 for spherical experiment, got d_Y={d_Y}. "
        "Check generate_spherical_data output shapes."
    )

    # ── Train CWAEs ───────────────────────────────────────────────────────────
    print("[exp2] Training CWAE1, CWAE2, CWAE3 ...")
    cwae_models = _train_all_cwaes(Y_train, X_train, seed)

    # ── Fit LREnKF on training pairs ─────────────────────────────────────────
    # Y_train already encodes h(X) + noise; LREnKF uses a linear approximation
    # fitted from these empirical pairs — h is NOT re-applied inside LREnKF.
    print("[exp2] Fitting LREnKF on (Y_train, X_train) ...")
    lrenkf = LREnKF()
    lrenkf.fit(Y_train, X_train)

    # ── Per-query evaluation ──────────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_w2: dict[str, dict[float, float]] = {m: {} for m in _METHOD_NAMES}
    query_samples: dict[float, dict[str, np.ndarray]] = {}

    for y_val in QUERY_VALUES:
        y_query = np.array([[y_val]], dtype=np.float32)   # shape (1, 1)
        print(f"\n[exp2] ── Query y={y_val} ─────────────────────────────────")

        per_method: dict[str, np.ndarray] = {}

        for name, model in zip(_CWAE_NAMES, cwae_models):
            print(f"[exp2]   Sampling {N_TEST} from {name} ...")
            per_method[name] = _cwae_samples(model, y_query, N_TEST)

        print(f"[exp2]   Sampling {N_TEST} from LREnKF ...")
        per_method["LREnKF"] = lrenkf.sample(
            y_query, N_TEST, X_train, obs_noise_std=SIGMA_OBS
        )

        print(f"[exp2]   Computing SIR reference ({_N_SIR:,} particles) ...")
        per_method["SIR"] = sir_reference_posterior_spherical(
            y_val,
            _N_SIR,
            D_X,
            SIGMA_OBS,
            seed=seed,
        )

        query_samples[y_val] = per_method

        # Compute W2 for each non-SIR method
        sir_ref = per_method["SIR"]
        for name in _METHOD_NAMES:
            w2 = float(compute_w2(per_method[name], sir_ref, reg=0.05))
            all_w2[name][y_val] = w2
            print(f"[exp2]   W2({name:8s}, SIR | y={y_val}) = {w2:.4f}")

    # ── Scatter plot — 2 rows × 5 cols ────────────────────────────────────────
    plot_order = _CWAE_NAMES + ["LREnKF", "SIR"]
    n_rows = len(QUERY_VALUES)
    n_cols = len(plot_order)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))

    for row_i, y_val in enumerate(QUERY_VALUES):
        per_method = query_samples[y_val]
        radius = float(np.sqrt(y_val))

        for col_j, name in enumerate(plot_order):
            ax = axes[row_i, col_j]
            X = per_method[name]
            ax.scatter(X[:, 0], X[:, 1], s=3, alpha=0.35, rasterized=True)
            _draw_circle(ax, radius)
            ax.set_aspect("equal")
            ax.set_title(f"{name}  |  y={y_val}", fontsize=10)
            ax.set_xlabel("$x_1$")
            ax.set_ylabel("$x_2$")
            if col_j == 0:
                ax.set_ylabel(f"y = {y_val}\n$x_2$")

    fig.suptitle("Exp 2 — Spherical Posterior Samples", fontsize=13)
    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp2_figure.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"\n[exp2] Figure saved → {fig_path}")

    # ── results/exp2_w2.csv ───────────────────────────────────────────────────
    w2_csv_path = os.path.join(RESULTS_DIR, "exp2_w2.csv")
    w2_csv_rows = [
        {
            "method": name,
            "d_X_or_query": y_val,
            "w2_mean": all_w2[name][y_val],
            "w2_std": 0.0,  # single seed; extend with multi-seed loop if needed
        }
        for name in _METHOD_NAMES
        for y_val in QUERY_VALUES
    ]
    with open(w2_csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["method", "d_X_or_query", "w2_mean", "w2_std"]
        )
        writer.writeheader()
        writer.writerows(w2_csv_rows)
    print(f"[exp2] W2 CSV saved → {w2_csv_path}")

    # ── results/RESULTS.md ────────────────────────────────────────────────────
    md_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(md_path, "a") as fh:
        fh.write("\n## Experiment 2 — Spherical Posterior W2 Distance to SIR Reference\n\n")
        header_cells = ["Method"] + [f"y={y}" for y in QUERY_VALUES]
        fh.write("| " + " | ".join(header_cells) + " |\n")
        fh.write("| " + " | ".join(["---"] * len(header_cells)) + " |\n")
        for name in _METHOD_NAMES:
            vals = [f"{all_w2[name].get(y, float('nan')):.4f}" for y in QUERY_VALUES]
            fh.write("| " + " | ".join([name] + vals) + " |\n")
    print(f"[exp2] RESULTS.md updated → {md_path}")

    return all_w2


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Experiment 2: Spherical Posterior Estimation")
    print("=" * 60)

    w2_results = run_spherical_experiment(seed=0)

    print("\nW2 results summary:")
    print(f"  {'Method':<10}  {'y=1.0':>8}  {'y=2.0':>8}")
    print("  " + "-" * 30)
    for method in _METHOD_NAMES:
        vals = [f"{w2_results[method].get(y, float('nan')):.4f}" for y in QUERY_VALUES]
        print(f"  {method:<10}  {'  '.join(vals)}")

    print("\n[exp2] Done. All results saved to results/")
