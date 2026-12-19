"""Train the noise-condition estimator (presence + level of every noise type from the noisy patch only)."""
import argparse
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seismic_denoise.config import make_config
from seismic_denoise.data import PatchDataset, prepare_data
from seismic_denoise.estimator import train_estimator
from seismic_denoise.utils import seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segy", required=True)
    ap.add_argument("--out", required=True, help="e.g. runs/estimator.pth")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patches-per-epoch", type=int, default=6000)
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides, e.g. --set base_ch=32 'patch_hw=(128,64)'")
    ap.add_argument("--dx", type=float)
    a = ap.parse_args()
    extra = {kv.split("=", 1)[0]: ast.literal_eval(kv.split("=", 1)[1]) for kv in a.set}
    ov = {"dx_m": a.dx} if a.dx else {}
    ov.update(extra)
    cfg = make_config("full", **ov)
    seed_everything(cfg.seed)
    d = prepare_data(a.segy, cfg)
    tr = PatchDataset(d["sec"], d["index"]["train"], cfg, fixed_noise=False)
    va = PatchDataset(d["sec"], d["index"]["val"], cfg, fixed_noise=True, seed=789)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    train_estimator(cfg, tr, va, Path(a.out), epochs=a.epochs, patches_per_epoch=a.patches_per_epoch)


if __name__ == "__main__":
    main()
