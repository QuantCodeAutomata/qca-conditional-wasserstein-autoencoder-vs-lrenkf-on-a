"""Conditional Wasserstein Autoencoder (CWAE) PyTorch models.

Three block-triangular generator variants (CWAE1, CWAE2, CWAE3) share a
common Encoder_Y / Decoder_Y backbone and differ in how the X-branch encoder
and decoder are conditioned.

Custom — no library equivalent for CWAE block-triangular generators.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Standard MLP with ReLU hidden activations and no output activation.

    Parameters
    ----------
    in_dim, out_dim : int
    hidden_dim : int
        Width of every hidden layer.
    n_layers : int
        Total number of linear layers (≥ 1).
        With n_layers=3: Linear→ReLU→Linear→ReLU→Linear.
    """

    def __init__(self, in_dim, out_dim, hidden_dim=128, n_layers=3):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    """Binary discriminator for latent GAN training, using LeakyReLU.

    Maps concatenated (z_hat, u_hat) to a scalar logit.

    Parameters
    ----------
    in_dim : int
        d_Z + d_U
    hidden_dim : int
    n_layers : int
    """

    def __init__(self, in_dim, hidden_dim=128, n_layers=3):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LeakyReLU(0.2))
        self.net = nn.Sequential(*layers)

    def forward(self, z, u):
        return self.net(torch.cat([z, u], dim=-1))


# ---------------------------------------------------------------------------
# Named encoder / decoder wrappers
# ---------------------------------------------------------------------------

class Encoder_Y(nn.Module):
    """Phi_Y: y → z_hat  (d_Y → d_Z)."""

    def __init__(self, d_Y, d_Z, hidden_dim=128, n_layers=3):
        super().__init__()
        self.net = MLP(d_Y, d_Z, hidden_dim, n_layers)

    def forward(self, y):
        return self.net(y)


class Decoder_Y(nn.Module):
    """G_Y: z_hat → y_hat  (d_Z → d_Y)."""

    def __init__(self, d_Z, d_Y, hidden_dim=128, n_layers=3):
        super().__init__()
        self.net = MLP(d_Z, d_Y, hidden_dim, n_layers)

    def forward(self, z):
        return self.net(z)


class Encoder_X_joint(nn.Module):
    """overline_Phi_X: (y, x) → u_hat  (d_Y + d_X → d_U).  CWAE1."""

    def __init__(self, d_Y, d_X, d_U, hidden_dim=128, n_layers=3):
        super().__init__()
        self.net = MLP(d_Y + d_X, d_U, hidden_dim, n_layers)

    def forward(self, y, x):
        return self.net(torch.cat([y, x], dim=-1))


class Encoder_X_cond(nn.Module):
    """Phi_X: (z_hat, x) → u_hat  (d_Z + d_X → d_U).  CWAE2, CWAE3."""

    def __init__(self, d_Z, d_X, d_U, hidden_dim=128, n_layers=3):
        super().__init__()
        self.net = MLP(d_Z + d_X, d_U, hidden_dim, n_layers)

    def forward(self, z, x):
        return self.net(torch.cat([z, x], dim=-1))


class Decoder_X_joint(nn.Module):
    """overline_G_X: (z_hat, u_hat) → x_hat  (d_Z + d_U → d_X).  CWAE1, CWAE3."""

    def __init__(self, d_Z, d_U, d_X, hidden_dim=128, n_layers=3):
        super().__init__()
        self.net = MLP(d_Z + d_U, d_X, hidden_dim, n_layers)

    def forward(self, z, u):
        return self.net(torch.cat([z, u], dim=-1))


class Decoder_X_cond(nn.Module):
    """G_X: (y_hat, u_hat) → x_hat  (d_Y + d_U → d_X).  CWAE2."""

    def __init__(self, d_Y, d_U, d_X, hidden_dim=128, n_layers=3):
        super().__init__()
        self.net = MLP(d_Y + d_U, d_X, hidden_dim, n_layers)

    def forward(self, y_hat, u):
        return self.net(torch.cat([y_hat, u], dim=-1))


# ---------------------------------------------------------------------------
# CWAE variants
# ---------------------------------------------------------------------------

class CWAE1(nn.Module):
    """Block-triangular CWAE variant 1.

    Encoders / decoders
    -------------------
    Phi_Y         : y         → z_hat          (Encoder_Y)
    G_Y           : z_hat     → y_hat          (Decoder_Y)
    overline_Phi_X: (y, x)    → u_hat          (Encoder_X_joint)
    overline_G_X  : (z_hat, u)→ x_hat          (Decoder_X_joint)
    Discriminator : (z_hat, u)→ logit
    """

    def __init__(self, d_Y, d_X, d_Z, d_U, hidden_dim=128, n_layers=3):
        super().__init__()
        self.d_Z = d_Z
        self.d_U = d_U
        self.enc_y = Encoder_Y(d_Y, d_Z, hidden_dim, n_layers)
        self.dec_y = Decoder_Y(d_Z, d_Y, hidden_dim, n_layers)
        self.enc_x = Encoder_X_joint(d_Y, d_X, d_U, hidden_dim, n_layers)
        self.dec_x = Decoder_X_joint(d_Z, d_U, d_X, hidden_dim, n_layers)
        self.discriminator = Discriminator(d_Z + d_U, hidden_dim, n_layers)

    def forward(self, y, x):
        """Alias for encode(); enables model(y, x) syntax."""
        return self.encode(y, x)

    def encode(self, y, x):
        """Return (z_hat, u_hat, y_hat, x_hat)."""
        z_hat = self.enc_y(y)
        u_hat = self.enc_x(y, x)
        y_hat = self.dec_y(z_hat)
        x_hat = self.dec_x(z_hat, u_hat)
        return z_hat, u_hat, y_hat, x_hat

    def decode(self, z_hat, u_hat):
        """Decode latents to x_hat."""
        return self.dec_x(z_hat, u_hat)

    def generate(self, y, u):
        """Sample x given observation y and prior noise u."""
        z_hat = self.enc_y(y)
        return self.dec_x(z_hat, u)


class CWAE2(nn.Module):
    """Block-triangular CWAE variant 2.

    Encoders / decoders
    -------------------
    Phi_Y : y           → z_hat          (Encoder_Y)
    G_Y   : z_hat       → y_hat          (Decoder_Y)
    Phi_X : (z_hat, x)  → u_hat          (Encoder_X_cond)
    G_X   : (y_hat, u)  → x_hat          (Decoder_X_cond)
    Discriminator : (z_hat, u) → logit
    """

    def __init__(self, d_Y, d_X, d_Z, d_U, hidden_dim=128, n_layers=3):
        super().__init__()
        self.d_Z = d_Z
        self.d_U = d_U
        self.enc_y = Encoder_Y(d_Y, d_Z, hidden_dim, n_layers)
        self.dec_y = Decoder_Y(d_Z, d_Y, hidden_dim, n_layers)
        self.enc_x = Encoder_X_cond(d_Z, d_X, d_U, hidden_dim, n_layers)
        self.dec_x = Decoder_X_cond(d_Y, d_U, d_X, hidden_dim, n_layers)
        self.discriminator = Discriminator(d_Z + d_U, hidden_dim, n_layers)

    def forward(self, y, x):
        """Alias for encode(); enables model(y, x) syntax."""
        return self.encode(y, x)

    def encode(self, y, x):
        """Return (z_hat, u_hat, y_hat, x_hat)."""
        z_hat = self.enc_y(y)
        u_hat = self.enc_x(z_hat, x)
        y_hat = self.dec_y(z_hat)
        x_hat = self.dec_x(y_hat, u_hat)
        return z_hat, u_hat, y_hat, x_hat

    def decode(self, y_hat, u_hat):
        """Decode latents to x_hat."""
        return self.dec_x(y_hat, u_hat)

    def generate(self, y, u):
        """Sample x given observation y and prior noise u."""
        z_hat = self.enc_y(y)
        y_hat = self.dec_y(z_hat)
        return self.dec_x(y_hat, u)


class CWAE3(nn.Module):
    """Block-triangular CWAE variant 3.

    Encoders / decoders
    -------------------
    Phi_Y         : y           → z_hat          (Encoder_Y)
    G_Y           : z_hat       → y_hat          (Decoder_Y)
    Phi_X         : (z_hat, x)  → u_hat          (Encoder_X_cond)
    overline_G_X  : (z_hat, u)  → x_hat          (Decoder_X_joint)
    Discriminator : (z_hat, u)  → logit
    """

    def __init__(self, d_Y, d_X, d_Z, d_U, hidden_dim=128, n_layers=3):
        super().__init__()
        self.d_Z = d_Z
        self.d_U = d_U
        self.enc_y = Encoder_Y(d_Y, d_Z, hidden_dim, n_layers)
        self.dec_y = Decoder_Y(d_Z, d_Y, hidden_dim, n_layers)
        self.enc_x = Encoder_X_cond(d_Z, d_X, d_U, hidden_dim, n_layers)
        self.dec_x = Decoder_X_joint(d_Z, d_U, d_X, hidden_dim, n_layers)
        self.discriminator = Discriminator(d_Z + d_U, hidden_dim, n_layers)

    def forward(self, y, x):
        """Alias for encode(); enables model(y, x) syntax."""
        return self.encode(y, x)

    def encode(self, y, x):
        """Return (z_hat, u_hat, y_hat, x_hat)."""
        z_hat = self.enc_y(y)
        u_hat = self.enc_x(z_hat, x)
        y_hat = self.dec_y(z_hat)
        x_hat = self.dec_x(z_hat, u_hat)
        return z_hat, u_hat, y_hat, x_hat

    def decode(self, z_hat, u_hat):
        """Decode latents to x_hat."""
        return self.dec_x(z_hat, u_hat)

    def generate(self, y, u):
        """Sample x given observation y and prior noise u."""
        z_hat = self.enc_y(y)
        return self.dec_x(z_hat, u)
