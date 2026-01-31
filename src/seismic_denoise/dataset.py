from __future__ import annotations

from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import RunConfig
from .noise import add_mixed_noise_with_cond


class BP2004DenoiseDataset(Dataset):
    """
    Returns:
      inp: (2+cond_ch,H,W) = [noisy, mask(=1), cond...]
      tgt: (1,H,W) = clean
    """

    def __init__(self, patches: List[np.ndarray], seed: int, cfg: RunConfig):
        self.patches = patches
        self.seed = int(seed)
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int):
        clean = self.patches[idx]
        rng = np.random.RandomState(self.seed + idx)
        clean_n, noisy_n, _info, cond = add_mixed_noise_with_cond(clean, rng, self.cfg)

        mask = np.ones_like(clean_n, dtype=np.float32)

        inp = np.concatenate(
            [noisy_n[None, ...], mask[None, ...], cond],
            axis=0,
        ).astype(np.float32)

        tgt = clean_n[None, ...].astype(np.float32)

        return torch.from_numpy(inp), torch.from_numpy(tgt)
