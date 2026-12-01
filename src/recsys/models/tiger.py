"""Autoregressive recommender over Semantic IDs (TIGER-style, Li et al. 2023).

Instead of scoring every item by dot product, we GENERATE the next item's
semantic ID token-by-token with a small causal transformer. At inference the
generated codes are looked up in a hash table of item IDs.

Token layout per item: [BOS] c1 c2 c3 [EOS]   (n_levels codes)
User history:          [BOS] item1 item2 ... itemN
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticIDRecommender(nn.Module):
    def __init__(
        self,
        n_items: int,
        codebook_size: int = 256,
        n_levels: int = 3,
        dim: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_len: int = 200,
    ) -> None:
        super().__init__()
        self.n_items = n_items
        self.codebook_size = codebook_size
        self.n_levels = n_levels

        # special tokens: 0 = PAD, 1 = BOS, 2 = EOS; codes start at 3
        self.pad_id, self.bos_id, self.eos_id, self.code_offset = 0, 1, 2, 3
        vocab = 3 + n_levels * codebook_size

        self.tok_emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

        self.max_len = max_len

    # ------------------------------------------------------------------ helpers
    def item_to_tokens(self, codes: torch.Tensor) -> torch.Tensor:
        """(B, n_levels) code ids -> (B, n_levels) vocab token ids."""
        return codes + self.code_offset

    def tokens_to_codes(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens - self.code_offset

    def _causal_forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens (B, T) -> logits (B, T, vocab)."""
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0)
        x = self.dropout(self.tok_emb(tokens) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(T, T, device=tokens.device, dtype=torch.bool), diagonal=1)
        pad_mask = tokens == self.pad_id
        x = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)
        return self.head(self.norm(x))

    # ------------------------------------------------------------------ training
    def loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Teacher-forced cross-entropy. inputs/targets are aligned token
        streams (targets use PAD id where loss should be ignored)."""

        logits = self._causal_forward(inputs)  # (B, T, vocab)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=self.pad_id,
        )

    # ------------------------------------------------------------------ inference
    @staticmethod
    def tokens_of_codes(codes: torch.Tensor, code_offset: int) -> torch.Tensor:
        return codes + code_offset

    @torch.no_grad()
    def logprob_item_codes(
        self,
        history: torch.Tensor,
        item_codes: torch.Tensor,
        user_chunk: int = 8,
        item_chunk: int = 256,
    ) -> np.ndarray:
        """Exact log P(item | history) for EVERY item — full-ranking evaluation.

        One forward pass per (user group, item chunk) yields all n_levels
        conditional probabilities, because a row [history, codes] lets us read
        the logits that predict code 1, 2 and 3 at three consecutive positions.

        History rows are bucketed by their real (unpadded) length: leading PAD
        tokens make a causal attention row fully-masked, which yields NaN that
        can contaminate the whole row — so we score without any padding.

        history:    (B, L) token stream, may be left-padded with 0
        item_codes: (n_items, n_levels) raw code ids
        returns:    (B, n_items) summed log-probabilities
        """
        self.eval()
        B = history.shape[0]
        n_items, n_levels = item_codes.shape
        device = history.device
        toks_all = (item_codes.to(torch.long) + self.code_offset).to(device)

        out = torch.full((B, n_items), float("-inf"), dtype=torch.float32, device=device)

        # real token length per user (pad id 0 never equals BOS/codes)
        real_len = (history != self.pad_id).sum(dim=1)

        for length in torch.unique(real_len).tolist():
            idx = (real_len == length).nonzero(as_tuple=True)[0]
            hist = history[idx][:, -length:] if length else history[idx][:, 0:0]
            b = hist.size(0)
            blank = length - 1  # last history position predicts the 1st code token
            for u0 in range(0, b, user_chunk):
                hg = hist[u0:u0 + user_chunk]                  # (b, length)
                bb = hg.size(0)
                for i0 in range(0, n_items, item_chunk):
                    toks = toks_all[i0:i0 + item_chunk]        # (k, n_levels)
                    k = toks.size(0)
                    rows = torch.cat(
                        [hg.unsqueeze(1).expand(bb, k, length),
                         toks.unsqueeze(0).expand(bb, k, n_levels)],
                        dim=2,
                    ).reshape(bb * k, length + n_levels)

                    logits = self._causal_forward(rows)
                    logprobs = torch.log_softmax(logits.float(), dim=-1)

                    total = torch.zeros(bb * k, device=device)
                    for lv in range(n_levels):
                        step = logprobs[:, blank + lv, :]        # (b*k, vocab)
                        want = (
                            toks[:, lv].unsqueeze(0).expand(bb, k).reshape(-1)
                        )                                       # (b*k,)
                        total = total + step.gather(1, want.unsqueeze(1)).squeeze(1)
                    out[idx[u0:u0 + bb], i0:i0 + k] = total.reshape(bb, k)
        return out.cpu().numpy()

    @torch.no_grad()
    def generate(
        self,
        history_codes: torch.Tensor,
        n_levels: int | None = None,
    ) -> torch.Tensor:
        """Greedy decode the next item's codes given a history of code tokens.

        history_codes: (B, T) token ids (already offset), padded with 0.
        Returns (B, n_levels) raw code ids.
        """
        n_levels = n_levels or self.n_levels
        self.eval()
        tokens = history_codes
        generated: list[torch.Tensor] = []
        for _ in range(n_levels):
            logits = self._causal_forward(tokens)[:, -1, :]  # (B, vocab)
            # only allow valid code tokens for this level
            mask = torch.full_like(logits, float("-inf"))
            lo = self.code_offset
            hi = self.code_offset + self.codebook_size
            mask[:, lo:hi] = 0.0
            if generated:
                # forbid codes already used (duplicate codes collapse IDs)
                used = torch.cat(generated, dim=1)
                mask.scatter_(1, used + self.code_offset, float("-inf"))
            choice = (logits + mask).argmax(dim=1, keepdim=True)
            generated.append(choice)
            tokens = torch.cat([tokens, choice], dim=1)
        return self.tokens_to_codes(torch.cat(generated, dim=1))
