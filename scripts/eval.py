from __future__ import annotations

import argparse
from pathlib import Path

from seismic_denoise.config import RunConfig
from seismic_denoise.eval_loop import export_topk_from_eval
from seismic_denoise.patches import extract_patches_strict, filter_patches
from seismic_denoise.segy_loader import load_single_segy_as_section, normalize_bp_section


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--segy", type=str, required=True, help="Path to input SEGY file")
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pth)")
    p.add_argument("--out", type=str, default="runs/eval_100_topk", help="Output directory")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = RunConfig()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) load + normalize
    sec = load_single_segy_as_section(Path(args.segy))
    sec_norm = normalize_bp_section(sec)

    # 2) extract + filter patches
    patches = extract_patches_strict(sec_norm, cfg.patch_hw, cfg.stride_hw)
    patches = filter_patches(patches, cfg)

    n = len(patches)
    split_idx = int(cfg.train_split * n)
    patches_val = patches[split_idx:]

    csv_path, txt_path = export_topk_from_eval(
        ckpt_path=Path(args.ckpt),
        patches_val=patches_val,
        out_dir=out_dir,
        cfg=cfg,
    )

    print(f"Saved: {csv_path}")
    print(f"Saved: {txt_path}")


if __name__ == "__main__":
    main()
