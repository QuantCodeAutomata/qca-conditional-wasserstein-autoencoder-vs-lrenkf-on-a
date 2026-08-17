"""Training utilities for CWAE models.

Implements equation (26) from the paper: reconstruction loss + GAN-based
Jensen-Shannon latent discrepancy with alternating generator / discriminator
updates.
"""

import numpy as np
import torch
import torch.nn as nn


def train_cwae(
    model,
    Y_train,
    X_train,
    d_Z,
    d_U,
    hidden_dim=128,
    epochs=200,
    batch_size=256,
    lr=1e-3,
    lambda_lat=1.0,
    seed=None,
    device="cpu",
):
    """Train a CWAE model with reconstruction + GAN latent-matching loss.

    Parameters
    ----------
    model : type or CWAE1 | CWAE2 | CWAE3 instance
        Either a CWAE class (will be instantiated from data dims) or a
        pre-built model instance.
    Y_train : array-like, shape (N, d_Y)
    X_train : array-like, shape (N, d_X)
    d_Z : int
        Dimension of the Y-latent space.
    d_U : int
        Dimension of the X-latent space.
    hidden_dim : int
        Width of all MLP hidden layers (used when *model* is a class).
    epochs : int
    batch_size : int
    lr : float
        Learning rate for Adam (both generator and discriminator).
    lambda_lat : float
        Weight on the GAN latent-matching loss.
    seed : int or None
        Optional RNG seed for reproducibility.
    device : str

    Returns
    -------
    model : trained model (moved to `device`)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    Y_arr = np.asarray(Y_train, dtype=np.float32)
    X_arr = np.asarray(X_train, dtype=np.float32)

    # Accept either a class (auto-build) or an already-instantiated model.
    import inspect
    if inspect.isclass(model):
        d_Y = Y_arr.shape[1]
        d_X = X_arr.shape[1]
        model = model(d_Y, d_X, d_Z, d_U, hidden_dim=hidden_dim)

    model = model.to(device)

    Y_t = torch.as_tensor(Y_arr, dtype=torch.float32, device=device)
    X_t = torch.as_tensor(X_arr, dtype=torch.float32, device=device)
    N = Y_t.shape[0]

    # Generator params: everything except the discriminator
    gen_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("discriminator")
    ]
    disc_params = list(model.discriminator.parameters())

    gen_opt = torch.optim.Adam(gen_params, lr=lr)
    disc_opt = torch.optim.Adam(disc_params, lr=lr)

    bce = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)

        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            y_b = Y_t[idx]
            x_b = X_t[idx]
            bs = y_b.shape[0]

            # Prior samples (z_i, u_i) ~ N(0, I)
            z_prior = torch.randn(bs, d_Z, device=device)
            u_prior = torch.randn(bs, d_U, device=device)

            # ---- Forward pass ----
            z_hat, u_hat, y_hat, x_hat = model.encode(y_b, x_b)

            # Reconstruction loss  ||x - x_hat||^2 + ||y - y_hat||^2
            recon_loss = (
                ((x_b - x_hat) ** 2).mean() + ((y_b - y_hat) ** 2).mean()
            )

            # ---- Discriminator update ----
            # Teach D to output 1 for prior samples and 0 for encoded samples.
            disc_opt.zero_grad()
            real_logits = model.discriminator(z_prior, u_prior)
            fake_logits = model.discriminator(z_hat.detach(), u_hat.detach())
            disc_loss = bce(fake_logits, torch.zeros_like(fake_logits)) + \
                        bce(real_logits, torch.ones_like(real_logits))
            disc_loss.backward()
            disc_opt.step()

            # ---- Generator update ----
            # Non-saturating GAN: minimise -log D(z_hat, u_hat) ≡ BCE(logit, 1).
            gen_opt.zero_grad()
            fake_logits_gen = model.discriminator(z_hat, u_hat)
            gen_gan_loss = bce(fake_logits_gen, torch.ones_like(fake_logits_gen))
            gen_loss = recon_loss + lambda_lat * gen_gan_loss
            gen_loss.backward()
            gen_opt.step()

    model.eval()
    return model


def generate_samples(model, y_query, n_samples, d_U, device="cpu"):
    """Draw posterior samples x | y from a trained CWAE model.

    Parameters
    ----------
    model : trained CWAE1 | CWAE2 | CWAE3
    y_query : array-like, shape (d_Y,) or (1, d_Y)
        Single observation.
    n_samples : int
        Number of posterior samples to draw.
    d_U : int
        Dimension of the X-latent prior.
    device : str

    Returns
    -------
    ndarray, shape (n_samples, d_X)
    """
    model = model.to(device)
    model.eval()

    y = torch.as_tensor(np.asarray(y_query, dtype=np.float32), device=device)
    if y.dim() == 1:
        y = y.unsqueeze(0)                      # (1, d_Y)
    y_rep = y.expand(n_samples, -1)             # (n_samples, d_Y)

    with torch.no_grad():
        u = torch.randn(n_samples, d_U, device=device)
        x_samples = model.generate(y_rep, u)    # (n_samples, d_X)

    return x_samples.cpu().numpy()
