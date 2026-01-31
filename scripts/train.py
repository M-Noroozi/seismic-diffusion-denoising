from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from seismic_denoise.config import RunConfig
from seismic_denoise.dataset import BP2004DenoiseDataset
from seismic_denoise.patches import extract_patches_strict, filter_patches
from seismic_denoise.segy_loader import load_single_segy_as_section, normalize_bp_section
from seismic_denoise.train_loop import train_with_loaders


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--segy", type=str, required=True, help="Path to input SEGY file")
    p.add_argument("--out", type=str, default="runs/train_v3", help="Output run directory")
    p.add_argument("--batch", type=int, default=None, help="Override batch size")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = RunConfig()

    if args.batch is not None:
        cfg.batch_size = int(args.batch)
    if args.epochs is not None:
        cfg.epochs = int(args.epochs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) load + normalize
    sec = load_single_segy_as_section(Path(args.segy))
    sec_norm = normalize_bp_section(sec)

    # 2) extract + filter patches
    patches = extract_patches_strict(sec_norm, cfg.patch_hw, cfg.stride_hw)
    patches = filter_patches(patches, cfg)

    if len(patches) < 200:
        raise RuntimeError("Too few patches after filtering. Consider relaxing thresholds in config.")

    # 3) split train/val
    n = len(patches)
    split_idx = int(cfg.train_split * n)
    train_p = patches[:split_idx]
    val_p = patches[split_idx:]

    tr_ds = BP2004DenoiseDataset(train_p, seed=123, cfg=cfg)
    va_ds = BP2004DenoiseDataset(val_p, seed=456, cfg=cfg)

    tr_loader = DataLoader(
        tr_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        persistent_workers=False,
    )

    ckpt = train_with_loaders(tr_loader, va_loader, run_dir=out_dir, cfg=cfg)
    print(f"Saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
