"""Evaluate baselines + trained models on the held-out TEST shots.

python scripts/evaluate.py --segy FILE.segy --out results/main \
    --model full=runs/full/best.pth --model unet=runs/unet/best.pth --model abl_nocond=runs/abl_nocond/best.pth \
    [--estimator runs/estimator.pth] [--quick] [--n-per-scenario 24] [--steps 120]

Outputs: per_sample.csv, summary_PSNR.md, summary_SSIM.md, arrays/*.npy (for figures.py), meta.csv, eval_config.json"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seismic_denoise.config import RunConfig
from seismic_denoise.data import PatchDataset, prepare_data
from seismic_denoise.estimator import EstimatorWrapper
from seismic_denoise.evalutil import (build_eval_set, default_scenarios, markdown_table, quick_scenarios, run_all,
                                      write_rows)
from seismic_denoise.infer import Denoiser
from seismic_denoise.metrics import all_metrics
from seismic_denoise.noise import cond_from_vector, spec_to_str
from seismic_denoise.utils import ensure_dir, seed_everything


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", default=[], help="NAME=CKPT (repeatable)")
    ap.add_argument("--estimator")
    ap.add_argument("--quick", action="store_true", help="6 scenarios only")
    ap.add_argument("--n-per-scenario", type=int, default=24)
    ap.add_argument("--steps", type=int, help="DDIM steps (default: value stored in the checkpoint)")
    ap.add_argument("--guidance", type=float)
    ap.add_argument("--n-avg", type=int, default=1, help="average this many diffusion samples per patch")
    ap.add_argument("--ddim", choices=["legacy", "standard"], help="sampler variant (default: value stored in the checkpoint)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dx", type=float)
    ap.add_argument("--no-ema", action="store_true")
    a = ap.parse_args()

    out = ensure_dir(a.out)
    arr_dir = ensure_dir(out / "arrays")
    models = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        models[name] = Denoiser(path, use_ema=not a.no_ema, steps=a.steps, guidance=a.guidance, ddim=a.ddim, n_avg=a.n_avg)
        print(f"[MODEL] {name}: {path} (epoch {models[name].epoch}, kind={models[name].cfg.model_kind})")
    if not models:
        raise SystemExit("give at least one --model NAME=CKPT")
    cfg: RunConfig = next(iter(models.values())).cfg      # data / noise settings come from the first checkpoint
    if a.dx:
        cfg.dx_m = a.dx
    seed_everything(cfg.eval_seed)
    d = prepare_data(a.segy, cfg, out_dir=out)
    test = PatchDataset(d["sec"], d["index"]["test"], cfg, fixed_noise=True, seed=cfg.eval_seed)
    scen = quick_scenarios() if a.quick else default_scenarios()
    samples = build_eval_set(test, scen, a.n_per_scenario, cfg.eval_seed)
    print(f"[EVAL] test shots {d['split']['test'][0]}..{d['split']['test'][-1]} | scenarios={len(scen)} | samples={len(samples)}")

    outs, rows, clean, noisy = run_all(samples, cfg, models, batch=a.batch, seed=cfg.eval_seed)

    if a.estimator:
        est = EstimatorWrapper(a.estimator)
        vec = est.estimate(noisy)
        cond_est = np.stack([cond_from_vector(v, *cfg.patch_hw) for v in vec])
        for name, den in models.items():
            if den.cfg.use_noise_cond:
                nm = f"{name}[est-cond]"
                print(f"[EVAL] {nm}")
                outs[nm] = den.denoise(noisy, cond_est, seed=cfg.eval_seed, batch=a.batch)
                for n, s in enumerate(samples):
                    rows.append(dict(scenario=s["scenario"], group=s["group"], k=s["k"], patch=s["patch"], shot=s["shot"],
                                     spec=spec_to_str(s["spec"]), method=nm, **all_metrics(clean[n], outs[nm][n])))

    write_rows(rows, out / "per_sample.csv")
    np.save(arr_dir / "clean.npy", clean)
    for k, v in outs.items():
        np.save(arr_dir / (k.replace("/", "_") + ".npy"), v.astype(np.float32))
    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "scenario", "k", "patch", "shot", "t0", "x0", "spec"])
        for n, s in enumerate(samples):
            w.writerow([n, s["scenario"], s["k"], s["patch"], s["shot"], s["t0"], s["x0"], spec_to_str(s["spec"])])
    methods = list(outs.keys())
    names = [s["name"] for s in scen]
    for met in ("PSNR", "SSIM"):
        md = markdown_table(rows, methods, names, met)
        (out / f"summary_{met}.md").write_text(md)
    print("\n" + (out / "summary_PSNR.md").read_text())
    json.dump({"dt_s": cfg.dt_s, "dx_m": cfg.dx_m, "models": {k: a for k, a in zip(models, a.model)},
               "methods": methods, "split": d["info"]}, open(out / "eval_config.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
