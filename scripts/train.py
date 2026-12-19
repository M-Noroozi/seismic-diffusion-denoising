"""Train one experiment.   python scripts/train.py --segy FILE.segy --exp full --out runs/full

Experiments (see seismic_denoise/config.py): full, abl_nocond, abl_noaxial, abl_nospec, abl_notv, abl_noms, abl_noaux,
abl_nocfg, unet, unet_nocond, orig_single.
All experiments share the same shot split (it depends only on the number of shots and the split settings)."""
import argparse
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seismic_denoise.config import make_config
from seismic_denoise.data import PatchDataset, prepare_data
from seismic_denoise.train_loop import train
from seismic_denoise.utils import seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segy", required=True)
    ap.add_argument("--exp", default="full")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--patches-per-epoch", type=int, help="random subset of training patches per epoch (budget control)")
    ap.add_argument("--patience", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides, e.g. --set base_ch=32 'patch_hw=(128,64)'")
    ap.add_argument("--dx", type=float, help="receiver spacing in metres (used by the ground-roll simulator)")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()

    extra = {kv.split("=", 1)[0]: ast.literal_eval(kv.split("=", 1)[1]) for kv in a.set}
    ov = dict(epochs=a.epochs, batch_size=a.batch, train_patches_per_epoch=a.patches_per_epoch,
              patience=a.patience, num_workers=a.workers, dx_m=a.dx, seed=a.seed)
    ov = {k: v for k, v in ov.items() if v is not None}
    ov.update(extra)                      # --set has the last word
    cfg = make_config(a.exp, **ov)
    seed_everything(cfg.seed)
    d = prepare_data(a.segy, cfg, out_dir=a.out)
    tr = PatchDataset(d["sec"], d["index"]["train"], cfg, fixed_noise=False)
    va = PatchDataset(d["sec"], d["index"]["val"], cfg, fixed_noise=True, seed=456)
    print(f"[DATA] train patches={len(tr)} val patches={len(va)}  (test patches={len(d['index']['test'])} untouched)")
    ckpt = train(cfg, tr, va, Path(a.out))
    print("best checkpoint:", ckpt)


if __name__ == "__main__":
    main()
