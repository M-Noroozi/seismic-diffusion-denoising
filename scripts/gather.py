"""Denoise a COMPLETE test shot gather by overlapping tiles and check patch-boundary artefacts.

python scripts/gather.py --segy FILE.segy --model runs/full/best.pth --out results/gather --shot-offset 0 \
       --scenario G+C --level 0.5 [--seams] [--estimator runs/estimator.pth] [--steps 40]"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seismic_denoise.baselines import fk_reject, fx_decon, fx_median
from seismic_denoise.data import prepare_data
from seismic_denoise.estimator import EstimatorWrapper
from seismic_denoise.infer import Denoiser, tile_denoise
from seismic_denoise.metrics import all_metrics
from seismic_denoise.noise import apply_spec, cond_from_vector, cond_vector
from seismic_denoise.utils import ensure_dir, robust_v, seed_everything

SC = {"G": ("gaussian",), "I": ("impulsive",), "C": ("coherent",), "G+C": ("gaussian", "coherent"),
      "G+I": ("gaussian", "impulsive"), "I+C": ("impulsive", "coherent"), "G+I+C": ("gaussian", "impulsive", "coherent")}


def seam_ratio(err: np.ndarray, H: int, W: int, sH: int, sW: int) -> dict:
    """mean |error| in +-2 samples around tile boundaries relative to the mean |error| elsewhere (1.0 = no seams)."""
    ns, ntr = err.shape
    mb = np.zeros_like(err, bool)
    for t in range(sH, ns, sH):
        mb[max(t - 2, 0):t + 2, :] = True
    for x in range(sW, ntr, sW):
        mb[:, max(x - 2, 0):x + 2] = True
    return {"boundary": float(err[mb].mean()), "interior": float(err[~mb].mean()), "ratio": float(err[mb].mean() / err[~mb].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segy", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shot-offset", type=int, default=0, help="index inside the TEST shots")
    ap.add_argument("--scenario", default="G+C", choices=list(SC))
    ap.add_argument("--level", type=float, default=0.5)
    ap.add_argument("--coh-kind", default="groundroll")
    ap.add_argument("--estimator")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--ddim", choices=["legacy", "standard"])
    ap.add_argument("--guidance", type=float)
    ap.add_argument("--n-avg", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seams", action="store_true", help="also hard-stitch non-overlapping tiles to expose seams")
    a = ap.parse_args()
    out = ensure_dir(a.out)
    den = Denoiser(a.model, steps=a.steps, ddim=a.ddim, guidance=a.guidance, n_avg=a.n_avg)
    cfg = den.cfg
    seed_everything(cfg.eval_seed)
    d = prepare_data(a.segy, cfg, verbose=False)
    sid = d["split"]["test"][a.shot_offset]
    s0, s1 = d["slices"][sid]
    clean = d["sec"][:, s0:s1].copy()
    rng = np.random.default_rng(cfg.eval_seed)
    spec = {k: a.level for k in SC[a.scenario]}
    noisy = apply_spec(clean, spec, rng, cfg, a.coh_kind)
    H, W = cfg.patch_hw
    vec = cond_vector(spec, cfg)
    if a.estimator:
        est = EstimatorWrapper(a.estimator)
        fn_cond = lambda tiles: np.stack([cond_from_vector(v, H, W) for v in est.estimate(tiles)])
    else:
        c0 = cond_from_vector(vec, H, W)
        fn_cond = lambda tiles: np.broadcast_to(c0, (len(tiles),) + c0.shape).copy()
    fn = lambda tiles: den.denoise(tiles, fn_cond(tiles), seed=cfg.eval_seed, batch=a.batch)

    res = {"noisy": noisy}
    res["fx-median(k=5)"] = fx_median(noisy, 5)
    res["fx-decon(L=8)"] = fx_decon(noisy, 8)
    res["fk-reject"] = fk_reject(noisy, cfg.dt_s, cfg.dx_m)
    print("[GATHER] denoising with overlapping tiles ...")
    res["model(blend)"] = tile_denoise(fn, noisy, cfg.patch_hw, (H // 2, W // 2), a.batch, blend=True)
    metrics = {k: all_metrics(clean, v) for k, v in res.items()}
    seams = {}
    if a.seams:
        print("[GATHER] hard stitching (no overlap) ...")
        res["model(hard-stitch)"] = tile_denoise(fn, noisy, cfg.patch_hw, (H, W), a.batch, blend=False)
        metrics["model(hard-stitch)"] = all_metrics(clean, res["model(hard-stitch)"])
        seams["hard-stitch"] = seam_ratio(np.abs(res["model(hard-stitch)"] - clean), H, W, H, W)
    seams["blend"] = seam_ratio(np.abs(res["model(blend)"] - clean), H, W, H // 2, W // 2)
    seams["blend_vs_hard_grid"] = seam_ratio(np.abs(res["model(blend)"] - clean), H, W, H, W)
    json.dump({"shot": int(sid), "spec": spec, "metrics": metrics, "seam_ratio": seams}, open(out / "gather_metrics.json", "w"), indent=2)
    print(json.dumps({"metrics": {k: round(v["PSNR"], 2) for k, v in metrics.items()}, "seams": seams}, indent=1))
    np.savez_compressed(out / "gather_arrays.npz", clean=clean, **{k.replace("(", "_").replace(")", ""): v for k, v in res.items()})

    v = robust_v(clean, 99.0)
    show = [("clean", clean), ("noisy", noisy), ("model (overlap-add)", res["model(blend)"]),
            ("removed noise (noisy - model)", noisy - res["model(blend)"]), ("error (clean - model)", clean - res["model(blend)"])]
    if a.seams:
        show.append(("error (clean - hard stitch)", clean - res["model(hard-stitch)"]))
    fig, axs = plt.subplots(1, len(show), figsize=(3.4 * len(show), 8))
    for ax, (t, img) in zip(np.atleast_1d(axs), show):
        ax.imshow(img, cmap="seismic", aspect="auto", vmin=-v, vmax=v, extent=[0, img.shape[1], img.shape[0] * cfg.dt_s, 0])
        ax.set_title(t, fontsize=9); ax.set_xlabel("trace")
    fig.suptitle(f"test shot #{sid} | {a.scenario} level={a.level} | PSNR noisy {metrics['noisy']['PSNR']:.2f} -> model {metrics['model(blend)']['PSNR']:.2f} dB")
    fig.savefig(out / "gather.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
