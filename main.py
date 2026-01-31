"""
Seismic Diffusion Denoising (BP2004 SEGY) — Paper-ready script

Notes:
- No local hard-coded paths.
- No non-English comments in code.
- Use CLI args for mode, input SEGY path, and output directory.
"""

import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        type=str,
        default="export_top6_from_100",
        choices=["train", "export_top6_from_100"],
        help="Run mode.",
    )
    p.add_argument(
        "--segy_path",
        type=str,
        required=True,
        help="Path to input SEGY file.",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="outputs",
        help="Output directory for checkpoints and reports.",
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default="outputs/train_v3/bp2004_denoise_diffusion_v3.pth",
        help="Checkpoint path (used in export mode).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    segy_path = Path(args.segy_path)
    out_dir = Path(args.out_dir)
    ckpt_path = Path(args.ckpt)

    print(f"[INFO] mode={args.mode}")
    print(f"[INFO] segy_path={segy_path}")
    print(f"[INFO] out_dir={out_dir}")
    print(f"[INFO] ckpt={ckpt_path}")

    # Placeholder: in the next step we will paste the full pipeline code here,
    # wired to args.segy_path / args.out_dir / args.ckpt and args.mode.
    raise SystemExit(
        "main.py skeleton created. Next step: paste full code and connect it to CLI args."
    )


if __name__ == "__main__":
    main()
