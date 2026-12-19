from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import RunConfig
from .noise import make_sample, Spec


# ----------------------------------------------------------------------------- split + normalisation
def split_shots(n_shots: int, cfg: RunConfig) -> Dict[str, List[int]]:
    """Contiguous blocks of shot gathers with `split_gap_shots` unused shots between blocks."""
    ft, fv, fs = cfg.split_fracs
    g = cfg.split_gap_shots
    usable = n_shots - 2 * g
    n_tr = int(round(usable * ft / (ft + fv + fs)))
    n_va = int(round(usable * fv / (ft + fv + fs)))
    n_te = usable - n_tr - n_va
    if min(n_tr, n_va, n_te) < 1:
        raise ValueError(f"not enough shots ({n_shots}) for split {cfg.split_fracs} with gap {g}")
    tr = list(range(0, n_tr))
    va = list(range(n_tr + g, n_tr + g + n_va))
    te = list(range(n_tr + g + n_va + g, n_tr + g + n_va + g + n_te))
    return {"train": tr, "val": va, "test": te}


def traces_of(shot_ids: Sequence[int], slices: List[Tuple[int, int]]) -> np.ndarray:
    return np.concatenate([np.arange(*slices[i]) for i in shot_ids])


def train_stats(sec: np.ndarray, train_shots: Sequence[int], slices) -> Tuple[float, float]:
    """mean/std of the TRAIN shots only (every 5th trace for speed)."""
    cols = traces_of(train_shots, slices)[::5]
    x = sec[:, cols]
    return float(x.mean()), float(x.std() + 1e-8)


def normalize_section(sec: np.ndarray, mean: float, std: float) -> np.ndarray:
    g = (sec - mean) / std
    return (np.clip(g, -3.0, 3.0) / 3.0).astype(np.float32)


# ----------------------------------------------------------------------------- patch index
def build_patch_index(sec: np.ndarray, shot_ids: Sequence[int], slices, patch_hw, stride_hw, cfg: RunConfig,
                      verbose: bool = True) -> np.ndarray:
    """Rows are (t0, x0_abs, shot).  Patches never cross a shot boundary.  Same quality filters as the original code."""
    H, W = patch_hw
    sH, sW = stride_hw
    ns = sec.shape[0]
    rows = []
    n_tot = n_en = n_dead = n_zero = 0
    for sid in shot_ids:
        a, b = slices[sid]
        ntr = b - a
        if ntr < W:
            continue
        xs = np.arange(0, ntr - W + 1, sW)
        for t0 in range(0, ns - H + 1, sH):
            tm = np.abs(sec[t0:t0 + H, a:b]).mean(axis=0)                       # per-trace mean |.| in this time window
            win = np.lib.stride_tricks.sliding_window_view(tm, W)[xs]            # (nx, W)
            mean_abs = win.mean(axis=1)
            dead = (win < cfg.dead_trace_abs_mean_th).mean(axis=1)
            near0 = (win < cfg.near_zero_col_abs_mean_th).mean(axis=1)
            keep = (mean_abs >= cfg.energy_min_meanabs) & (dead <= cfg.dead_trace_max_frac) & (near0 <= cfg.near_zero_col_max_frac)
            n_tot += len(xs)
            n_en += int((mean_abs < cfg.energy_min_meanabs).sum())
            n_dead += int(((mean_abs >= cfg.energy_min_meanabs) & (dead > cfg.dead_trace_max_frac)).sum())
            n_zero += int(((mean_abs >= cfg.energy_min_meanabs) & (dead <= cfg.dead_trace_max_frac) & (near0 > cfg.near_zero_col_max_frac)).sum())
            for x in xs[keep]:
                rows.append((t0, a + int(x), sid))
    idx = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
    if verbose:
        print(f"[PATCHES] shots={len(shot_ids)} total={n_tot} kept={len(idx)} drop_energy={n_en} drop_dead={n_dead} drop_zero_cols={n_zero}")
    return idx


# ----------------------------------------------------------------------------- dataset
class PatchDataset(Dataset):
    """Yields (noisy_n, cond, clean_n) in the network domain.

    fixed_noise=False (training): a fresh noise realisation every time a patch is requested.
    fixed_noise=True  (val/test): the noise realisation of patch i is a deterministic function of (seed, i).
    """

    def __init__(self, sec_norm: np.ndarray, index: np.ndarray, cfg: RunConfig, fixed_noise: bool, seed: int = 0):
        self.sec = sec_norm
        self.index = index
        self.cfg = cfg
        self.fixed = fixed_noise
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.index)

    def clean_patch(self, i: int) -> np.ndarray:
        t0, x0, _ = self.index[i]
        H, W = self.cfg.patch_hw
        return self.sec[t0:t0 + H, x0:x0 + W]

    def _rng(self, i: int) -> np.random.Generator:
        if self.fixed:
            return np.random.default_rng([self.seed, int(i)])
        return np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))

    def sample(self, i: int, spec: Optional[Spec] = None, coh_kind: Optional[str] = None,
               rng: Optional[np.random.Generator] = None) -> dict:
        return make_sample(self.clean_patch(i), rng if rng is not None else self._rng(i), self.cfg, spec, coh_kind)

    def __getitem__(self, i: int):
        s = self.sample(i)
        return (torch.from_numpy(s["noisy_n"][None]), torch.from_numpy(s["cond"]), torch.from_numpy(s["clean_n"][None]))


def prepare_data(segy_path, cfg: RunConfig, out_dir: Optional[Path] = None, verbose: bool = True):
    """Load -> split shots -> normalise with TRAIN statistics -> patch indices.  Returns a dict."""
    from .segy_loader import load_section

    sec, meta = load_section(segy_path, cfg)
    if meta.get("dt_s"):
        cfg.dt_s = meta["dt_s"]
    slices = meta["shot_slices"]
    split = split_shots(len(slices), cfg)
    mean, std = train_stats(sec, split["train"], slices)
    sec_n = normalize_section(sec, mean, std)
    del sec
    idx = {
        "train": build_patch_index(sec_n, split["train"], slices, cfg.patch_hw, cfg.stride_hw, cfg, verbose),
        "val": build_patch_index(sec_n, split["val"], slices, cfg.patch_hw, cfg.eval_stride_hw, cfg, verbose),
        "test": build_patch_index(sec_n, split["test"], slices, cfg.patch_hw, cfg.eval_stride_hw, cfg, verbose),
    }
    info = {"n_shots": len(slices), "split_shots": {k: [v[0], v[-1]] for k, v in split.items()},
            "mean": mean, "std": std, "dt_s": cfg.dt_s, "n_patches": {k: int(len(v)) for k, v in idx.items()}}
    if verbose:
        print("[SPLIT]", json.dumps(info))
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(out_dir) / "split.json", "w") as f:
            json.dump(info, f, indent=2)
    return {"sec": sec_n, "slices": slices, "split": split, "index": idx, "info": info}
