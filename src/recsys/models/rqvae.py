"""RQ-VAE: Residual Quantized Variational AutoEncoder (van den Oord et al., 2017).

Turns a dense item embedding into a short tuple of discrete codes —
the "Semantic ID" of generative recommendation (TIGER, Li et al., 2023).

Training: straight-through estimator for the quantizer, codebook + commitment
losses (VQ losses) added to the reconstruction MSE.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """One codebook level with EMA codebook updates (van den Oord et al., 2017).

    EMA updates are what make VQ training stable: the codebook follows the
    assigned latents with an exponential moving average instead of receiving
    (sparse, easily-collapsed) gradient updates.
    """

    def __init__(
        self,
        codebook_size: int,
        dim: int,
        beta: float = 0.25,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.beta = beta
        self.decay = decay
        self.epsilon = epsilon
        self.codebook = nn.Embedding(codebook_size, dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / codebook_size, 1.0 / codebook_size)

        # EMA statistics (used to update the codebook, never trained by autograd)
        self.register_buffer("ema_cluster_size", torch.zeros(codebook_size))
        self.register_buffer("ema_w", torch.zeros(codebook_size, dim))
        self.register_buffer("usage", torch.zeros(codebook_size, dtype=torch.long))

    @torch.no_grad()
    def init_from_data(self, z: torch.Tensor) -> None:
        """Seed codebook vectors from encoder outputs (scale-matched, deterministic)."""
        n = min(self.codebook_size, z.size(0))
        idx = torch.randperm(z.size(0), device=z.device)[:n]
        self.codebook.weight.data[:n] = z[idx].clone()
        self.ema_w.copy_(self.codebook.weight.data)
        self.ema_cluster_size.zero_()
        self.usage.zero_()

    @torch.no_grad()
    def revive_dead_codes(self, z: torch.Tensor, min_usage: int = 1) -> int:
        """Reinitialise rarely-used codes to random encoder outputs."""
        dead = self.usage < min_usage
        n_dead = int(dead.sum())
        if n_dead == 0 or z.size(0) < n_dead:
            return 0
        idx = torch.randint(0, z.size(0), (n_dead,), device=z.device)
        samples = z[idx] + 0.01 * torch.randn_like(z[idx])
        self.codebook.weight.data[dead] = samples
        self.ema_w[dead] = samples
        self.ema_cluster_size[dead] = 1.0
        self.usage[dead] = 0
        return n_dead

    def _ema_update(self, codes: torch.Tensor, z: torch.Tensor) -> None:
        """VQ-VAE EMA update of cluster centres + sizes (van den Oord et al., 2017)."""
        onehot = F.one_hot(codes, self.codebook_size).to(z.dtype)
        counts = onehot.sum(0)                          # (K,) items assigned per code

        self.ema_cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        dw = onehot.t() @ z.detach()                    # (K, D)
        self.ema_w.mul_(self.decay).add_(dw, alpha=1 - self.decay)

        total = self.ema_cluster_size.sum()
        # Laplace smoothing keeps rarely-used codes alive
        n = (self.ema_cluster_size + self.epsilon) / (
            total + self.codebook_size * self.epsilon
        ) * total
        self.codebook.weight.data.copy_(self.ema_w / n.unsqueeze(1))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # distances: (B, K)
        d = (
            z.pow(2).sum(1, keepdim=True)
            - 2 * z @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(1)
        )
        codes = d.argmin(dim=1)
        z_q = self.codebook(codes)
        self.usage.index_add_(0, codes, torch.ones_like(codes))
        self._ema_update(codes, z.detach())

        # commitment loss only: the codebook itself is EMA-driven
        loss = self.beta * F.mse_loss(z_q.detach(), z)
        # straight-through: gradients pass through the quantizer unchanged
        z_q_st = z + (z_q - z).detach()
        return z_q_st, codes, loss


class ResidualQuantizer(nn.Module):
    """Stacks `n_levels` VectorQuantizers; each level quantizes the residual."""

    def __init__(self, codebook_size: int, dim: int, n_levels: int = 3, beta: float = 0.25) -> None:
        super().__init__()
        self.levels = nn.ModuleList(
            [VectorQuantizer(codebook_size, dim, beta) for _ in range(n_levels)]
        )

    @torch.no_grad()
    def init_from_data(self, z: torch.Tensor) -> None:
        for level in self.levels:
            level.init_from_data(z)

    @torch.no_grad()
    def revive_dead_codes(self, z: torch.Tensor, min_usage: int = 1) -> int:
        return sum(level.revive_dead_codes(z, min_usage) for level in self.levels)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, quantized, total_loss = z, torch.zeros_like(z), z.new_zeros(())
        codes = []
        for level in self.levels:
            z_q, code, loss = level(residual)
            residual = residual - z_q
            quantized = quantized + z_q
            codes.append(code)
            total_loss = total_loss + loss
        return quantized, torch.stack(codes, dim=1), total_loss

    @torch.no_grad()
    def encode(self, z: torch.Tensor) -> torch.Tensor:
        residual, codes = z, []
        for level in self.levels:
            d = (
                residual.pow(2).sum(1, keepdim=True)
                - 2 * residual @ level.codebook.weight.t()
                + level.codebook.weight.pow(2).sum(1)
            )
            code = d.argmin(dim=1)
            codes.append(code)
            residual = residual - level.codebook(code)
        return torch.stack(codes, dim=1)


class RecursiveKMeansQuantizer:
    """Deterministic residual-k-means quantizer → Semantic IDs.

    For a FIXED item catalog the IDs can be computed directly: k-means on the
    embeddings, then k-means again on each residual. Non-parametric, no
    codebook-collapse failure mode, and fully reproducible (fixed seed).

    This is the production version used by the main pipeline; the learned
    RQVAE above is kept as an ablation ("learned quantizer").
    """

    def __init__(
        self,
        codebook_size: int = 256,
        n_levels: int = 3,
        n_init: int = 10,
        max_iter: int = 300,
        seed: int = 42,
    ) -> None:
        self.codebook_size = codebook_size
        self.n_levels = n_levels
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed
        self.centroids: list[np.ndarray] = []

    def fit(self, x: "torch.Tensor | np.ndarray") -> "RecursiveKMeansQuantizer":
        import numpy as np
        from sklearn.cluster import KMeans

        X = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=np.float32)
        residual = X.astype(np.float32).copy()
        self.centroids = []
        for level in range(self.n_levels):
            k = min(self.codebook_size, len(np.unique(residual, axis=0)))
            km = KMeans(
                n_clusters=k, n_init=self.n_init, max_iter=self.max_iter,
                random_state=self.seed + level,
            ).fit(residual)
            centres = km.cluster_centers_
            residual = residual - centres[km.labels_]      # quantitative residual
            self.centroids.append(centres)
            print(f"[kmeans] level {level}: k={k} inertia={km.inertia_:.4f} "
                  f"used={len(np.unique(km.labels_))} "
                  f"residual_norm={np.linalg.norm(residual) / max(np.linalg.norm(X), 1e-9):.4f}")
        return self

    def encode(self, x: "torch.Tensor | np.ndarray") -> np.ndarray:
        import numpy as np

        X = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=np.float32)
        X = X.astype(np.float32)
        residual, codes = X.copy(), []
        for centres in self.centroids:
            d = (
                residual.pow(2).sum(1, keepdim=True)
                if hasattr(residual, "pow")
                else (residual ** 2).sum(1, keepdims=True)
            )
            d = (
                (residual ** 2).sum(1, keepdims=True)
                - 2 * residual @ centres.T
                + (centres ** 2).sum(1)
            )
            code = d.argmin(axis=1)
            codes.append(code)
            residual = residual - centres[code]
        return np.stack(codes, axis=1)


class RQVAE(nn.Module):
    """Learned residual-quantized VAE (ablation path; the production pipeline
    uses RecursiveKMeansQuantizer)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (512, 256),
        latent_dim: int = 64,
        codebook_size: int = 256,
        n_levels: int = 3,
        beta: float = 0.25,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        # encoder
        dims = [in_dim, *hidden_dims, latent_dim]
        enc = []
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        self.encoder = nn.Sequential(*enc[:-1])  # no activation after last

        self.quantizer = ResidualQuantizer(codebook_size, latent_dim, n_levels, beta)

        # decoder mirrors the encoder
        dims = [latent_dim, *reversed(hidden_dims), in_dim]
        dec = []
        for a, b in zip(dims[:-1], dims[1:]):
            dec += [nn.Linear(a, b), nn.GELU(), nn.Dropout(dropout)]
        # drop the final activation+dropout so the decoder ends with a Linear
        self.decoder = nn.Sequential(*dec[:-2])

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder(x)
        z_q, codes, vq_loss = self.quantizer(z)
        x_hat = self.decoder(z_q)
        recon = F.mse_loss(x_hat, x)
        total = recon + vq_loss
        return {
            "recon": x_hat,
            "codes": codes,
            "loss": total,
            "recon_loss": recon,
            "vq_loss": vq_loss,
        }

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, in_dim) -> codes (B, n_levels)."""
        return self.quantizer.encode(self.encoder(x))
