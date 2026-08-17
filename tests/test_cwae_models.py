import pytest
import torch
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.cwae import CWAE1, CWAE2, CWAE3

D_Y, D_X, D_Z, D_U = 6, 15, 4, 3
B = 8  # batch size


def make_models():
    cwae1 = CWAE1(d_Y=D_Y, d_X=D_X, d_Z=D_Z, d_U=D_U, hidden_dim=32)
    cwae2 = CWAE2(d_Y=D_Y, d_X=D_X, d_Z=D_Z, d_U=D_U, hidden_dim=32)
    cwae3 = CWAE3(d_Y=D_Y, d_X=D_X, d_Z=D_Z, d_U=D_U, hidden_dim=32)
    return cwae1, cwae2, cwae3


def test_cwae1_encode_shapes():
    model, _, _ = make_models()
    y = torch.randn(B, D_Y)
    x = torch.randn(B, D_X)
    z_hat, u_hat, y_hat, x_hat = model(y, x)
    assert z_hat.shape == (B, D_Z)
    assert u_hat.shape == (B, D_U)
    assert y_hat.shape == (B, D_Y)
    assert x_hat.shape == (B, D_X)


def test_cwae2_encode_shapes():
    _, model, _ = make_models()
    y = torch.randn(B, D_Y)
    x = torch.randn(B, D_X)
    z_hat, u_hat, y_hat, x_hat = model(y, x)
    assert z_hat.shape == (B, D_Z)
    assert u_hat.shape == (B, D_U)
    assert y_hat.shape == (B, D_Y)
    assert x_hat.shape == (B, D_X)


def test_cwae3_encode_shapes():
    _, _, model = make_models()
    y = torch.randn(B, D_Y)
    x = torch.randn(B, D_X)
    z_hat, u_hat, y_hat, x_hat = model(y, x)
    assert z_hat.shape == (B, D_Z)
    assert u_hat.shape == (B, D_U)
    assert y_hat.shape == (B, D_Y)
    assert x_hat.shape == (B, D_X)


def test_generate_shapes():
    cwae1, cwae2, cwae3 = make_models()
    y = torch.randn(1, D_Y)
    u = torch.randn(50, D_U)
    for model in [cwae1, cwae2, cwae3]:
        y_rep = y.expand(50, -1)
        samples = model.generate(y_rep, u)
        assert samples.shape == (50, D_X), f'{type(model).__name__}: {samples.shape}'


def test_discriminator_output_shape():
    cwae1, _, _ = make_models()
    z = torch.randn(B, D_Z)
    u = torch.randn(B, D_U)
    # Discriminator.forward(z, u) takes two separate tensors and cat internally
    logit = cwae1.discriminator(z, u)
    assert logit.shape == (B, 1)


def test_models_differentiable():
    cwae1, cwae2, cwae3 = make_models()
    y = torch.randn(4, D_Y, requires_grad=False)
    x = torch.randn(4, D_X, requires_grad=False)
    for model in [cwae1, cwae2, cwae3]:
        z_hat, u_hat, y_hat, x_hat = model(y, x)
        loss = x_hat.sum() + y_hat.sum()
        loss.backward()
        # Check gradients exist for at least one parameter
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad, f'{type(model).__name__} has no gradients'
