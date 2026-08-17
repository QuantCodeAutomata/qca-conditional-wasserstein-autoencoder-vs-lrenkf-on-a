import pytest
import torch
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.cwae import CWAE1, CWAE2, CWAE3
from src.utils.trainer import train_cwae, generate_samples


def test_train_cwae1_runs():
    np.random.seed(42)
    torch.manual_seed(42)
    N, d_Y, d_X, d_Z, d_U = 100, 4, 6, 2, 2
    Y = np.random.randn(N, d_Y).astype(np.float32)
    X = np.random.randn(N, d_X).astype(np.float32)
    model = CWAE1(d_Y=d_Y, d_X=d_X, d_Z=d_Z, d_U=d_U, hidden_dim=16)
    model = train_cwae(model, Y, X, d_Z=d_Z, d_U=d_U, epochs=3, batch_size=32,
                       lr=1e-3, lambda_lat=1.0, device='cpu')
    assert model is not None


def test_train_cwae2_runs():
    np.random.seed(0)
    N, d_Y, d_X, d_Z, d_U = 80, 4, 8, 2, 2
    Y = np.random.randn(N, d_Y).astype(np.float32)
    X = np.random.randn(N, d_X).astype(np.float32)
    model = CWAE2(d_Y=d_Y, d_X=d_X, d_Z=d_Z, d_U=d_U, hidden_dim=16)
    model = train_cwae(model, Y, X, d_Z=d_Z, d_U=d_U, epochs=3, batch_size=32,
                       lr=1e-3, lambda_lat=1.0, device='cpu')
    assert model is not None


def test_generate_samples_shape():
    torch.manual_seed(7)
    d_Y, d_X, d_Z, d_U = 4, 8, 2, 2
    model = CWAE3(d_Y=d_Y, d_X=d_X, d_Z=d_Z, d_U=d_U, hidden_dim=16)
    y_query = np.ones(d_Y, dtype=np.float32)
    samples = generate_samples(model, y_query, n_samples=50, d_U=d_U, device='cpu')
    assert samples.shape == (50, d_X)
    assert not np.any(np.isnan(samples))


def test_generate_samples_variability():
    # Generated samples should not all be identical
    torch.manual_seed(9)
    d_Y, d_X, d_Z, d_U = 4, 8, 2, 2
    model = CWAE1(d_Y=d_Y, d_X=d_X, d_Z=d_Z, d_U=d_U, hidden_dim=16)
    y_query = np.zeros(d_Y, dtype=np.float32)
    samples = generate_samples(model, y_query, n_samples=30, d_U=d_U, device='cpu')
    assert samples.std() > 0, 'Samples should have non-zero variance'
