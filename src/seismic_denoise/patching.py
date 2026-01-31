from typing import List, Tuple
import numpy as np

from .config import RunConfig


def extract_patches_strict(
    g: np.ndarray,
    patch_hw: Tuple[int, int],
    stride_hw: Tuple[int, int],
) -> List[np.ndarray]:
    """
    Strict extraction: only full patches, no padding.
    g: (ns, ntr)
    returns list of (H, W) patches
    """
    H, W = patch_hw
    sH, sW = stride_hw
    ns, ntr = g.shape

    out: List[np.ndarray] = []
    for t0 in range(0, ns - H + 1, sH):
        for x0 in range(0, ntr - W + 1, sW):
            p = g[t0 : t0 + H, x0 : x0 + W]
            if p.shape == (H, W):
                out.append(p.copy())
    return out


def filter_patches(patches: List[np.ndarray], cfg: RunConfig) -> List[np.ndarray]:
    """
    Drop:
      - low-energy patches
      - patches with too many dead traces
      - patches with too many near-zero columns
    """
    kept: List[np.ndarray] = []
    n0 = len(patches)
    drop_energy = 0
    drop_dead = 0
    drop_zero_cols = 0

    for p in patches:
        mean_abs = float(np.mean(np.abs(p)))
        if mean_abs < cfg.energy_min_meanabs:
            drop_energy += 1
            continue

        trace_mean_abs = np.mean(np.abs(p), axis=0)  # (W,)

        dead = (trace_mean_abs < cfg.dead_trace_abs_mean_th)
        frac_dead = float(dead.mean())
        if frac_dead > cfg.dead_trace_max_frac:
            drop_dead += 1
            continue

        near0 = (trace_mean_abs < cfg.near_zero_col_abs_mean_th)
        frac_near0 = float(near0.mean())
        if frac_near0 > cfg.near_zero_col_max_frac:
            drop_zero_cols += 1
            continue

        kept.append(p)

    print(
        f"[FILTER] total={n0} | kept={len(kept)} | "
        f"drop_energy={drop_energy} | drop_dead={drop_dead} | drop_zero_cols={drop_zero_cols}"
    )

    return kept
