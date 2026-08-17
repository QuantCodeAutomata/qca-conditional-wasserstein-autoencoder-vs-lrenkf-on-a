import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility (NumPy + PyTorch)."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(x: np.ndarray, device: str = 'cpu') -> torch.Tensor:
    """Convert a NumPy array to a float32 torch.Tensor on the given device."""
    return torch.tensor(x, dtype=torch.float32, device=device)


def to_numpy(x: torch.Tensor) -> np.ndarray:
    """Convert a torch.Tensor to a NumPy array (detached, on CPU)."""
    return x.detach().cpu().numpy()


def relative_mse(phi_samples_mean: np.ndarray, phi_true: np.ndarray) -> float:
    """
    Relative MSE: ||phi_samples_mean - phi_true||^2 / ||phi_true||^2.
    Used for Table II (exp_3).

    Args:
        phi_samples_mean: estimated quantity-of-interest, shape (d,)
        phi_true: reference / ground-truth value, shape (d,)
    Returns:
        Relative MSE as a scalar float
    """
    num = np.sum((phi_samples_mean - phi_true) ** 2)
    den = np.sum(phi_true ** 2)
    return float(num / (den + 1e-12))
