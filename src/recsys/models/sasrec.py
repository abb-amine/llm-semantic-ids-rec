"""SASRec: self-attentive sequential recommendation (Kang & McAuley, ICDM 2018).

Standard discriminative baseline. Pointwise next-item prediction with a
causal transformer over the item sequence; at eval, rank all items by dot
product with the final hidden state.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SASRec(nn.Module):
    def __init__(
        self,
        n_items: int,
        max_len: int = 200,
        dim: int = 128,
        n_layers: int = 2,
        n_heads: int = 2,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        # ids are 0..n_items-1 with 0 = padding -> shift real items by +1
        self.n_items = n_items
        self.max_len = max_len
        self.pad_id = pad_id
        self.vocab_size = n_items + 1  # +1 for the pad slot

        self.item_emb = nn.Embedding(self.vocab_size, dim, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm: much more stable
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, L) item ids with 0 = padding. Returns (B, L, dim) hidden states."""
        B, L = seq.shape
        positions = torch.arange(L, device=seq.device).unsqueeze(0)
        x = self.item_emb(seq + (seq > 0).long()) + self.pos_emb(positions)
        x = self.dropout(x)

        pad_mask = seq == self.pad_id  # True = ignore
        causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), diagonal=1)

        x = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)
        return self.norm(x)

    def logits(self, seq: torch.Tensor) -> torch.Tensor:
        """(B, L, n_items) scores for every position (weights tied to item_emb)."""
        h = self.forward(seq)
        # skip the pad embedding row: score real items 0..n_items-1
        weight = self.item_emb.weight[1:]  # (n_items, dim)
        return h @ weight.t()

    def loss(self, seq: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """seq (B, L), targets (B,) = item to predict at the LAST position."""
        logits = self.logits(seq)[:, -1, :]  # (B, n_items)
        return F.cross_entropy(logits, targets)

    @torch.no_grad()
    def score_last(self, seq: torch.Tensor) -> torch.Tensor:
        """(B, n_items) scores from the final position — used at evaluation."""
        return self.logits(seq)[:, -1, :]
