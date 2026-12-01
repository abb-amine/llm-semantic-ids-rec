"""PyTorch datasets for sequential next-item training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def build_user_sequences(interactions: pd.DataFrame) -> dict[int, list[int]]:
    """user_id -> chronological list of item_ids (requires sorted input or sorts it)."""
    inter = interactions.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
    return {
        int(u): grp["item_id"].tolist()
        for u, grp in inter.groupby("user_id", sort=False)
    }


class SeqTrainDataset(Dataset):
    """Sliding-window next-item prediction.

    Each index i yields (history, target) where history is the previous
    `max_len` items (right-padded with `pad_id`) and target is item i.
    """

    def __init__(
        self,
        sequences: dict[int, list[int]],
        max_len: int = 200,
        pad_id: int = 0,
    ) -> None:
        self.max_len = max_len
        self.pad_id = pad_id
        self.samples: list[tuple[list[int], int]] = []
        for seq in sequences.values():
            for t in range(1, len(seq)):
                hist = seq[max(0, t - max_len):t]
                self.samples.append((hist, seq[t]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hist, target = self.samples[idx]
        # left-pad so the most recent item is always at the end
        pad = self.max_len - len(hist)
        hist_ids = [self.pad_id] * pad + hist if pad > 0 else hist[-self.max_len:]
        return (
            torch.tensor(hist_ids, dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
        )


@dataclass
class EvalCases:
    """Fixed evaluation inputs, shared by every model so numbers are comparable.

    history: (n_users, max_len) left-padded item ids
    targets: (n_users,) ground-truth next item
    is_cold: (n_users,) whether the target item is cold (for stratified metrics)
    """

    history: np.ndarray
    targets: np.ndarray
    is_cold: np.ndarray
    user_ids: np.ndarray

    def __len__(self) -> int:
        return len(self.targets)

    @classmethod
    def build(
        cls,
        sequences: dict[int, list[int]],
        test_pairs: pd.DataFrame,
        max_len: int = 200,
        pad_id: int = 0,
        cold_items: set[int] | None = None,
    ) -> "EvalCases":
        """`test_pairs` has columns [user_id, item_id] (the held-out target).

        History = everything the user did BEFORE the target (train + valid),
        which mirrors deployment: you never train on the target itself.
        """
        cold_items = cold_items or set()
        histories, targets, flags, uids = [], [], [], []
        for row in test_pairs.itertuples(index=False):
            seq = sequences.get(int(row.user_id))
            if not seq:
                continue
            # test_pairs target must be the last item of the full sequence
            if seq[-1] != int(row.item_id):
                # fall back: use all but the target as history
                hist = [i for i in seq if i != int(row.item_id)][-max_len:]
            else:
                hist = seq[:-1][-max_len:]
            pad = max_len - len(hist)
            histories.append(([pad_id] * pad + hist) if pad > 0 else hist[-max_len:])
            targets.append(int(row.item_id))
            flags.append(int(row.item_id) in cold_items)
            uids.append(int(row.user_id))
        return cls(
            history=np.asarray(histories, dtype=np.int64),
            targets=np.asarray(targets, dtype=np.int64),
            is_cold=np.asarray(flags, dtype=bool),
            user_ids=np.asarray(uids, dtype=np.int64),
        )

    def subset(self, mask: np.ndarray) -> "EvalCases":
        return EvalCases(
            history=self.history[mask],
            targets=self.targets[mask],
            is_cold=self.is_cold[mask],
            user_ids=self.user_ids[mask],
        )
