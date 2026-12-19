"""Sensitivity of the conditioned model to wrong / estimated noise conditions.

python scripts/sensitivity.py --segy FILE.segy --model runs/full/best.pth --out results/sensitivity [--estimator runs/estimator.pth]"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seismic_denoise.data import PatchDataset, prepare_data
from seismic_denoise.estimator import EstimatorWrapper
from seismic_denoise.evalutil import build_eval_set, quick_scenarios
from seismic_denoise.infer import Denoiser
from seismic_denoise.metrics import all_metrics
from seismic_denoise.noise import cond_from_vector, cond_vector
from seismic_denoise.utils import ensure_dir, seed_everything


def perturb(vec: np.ndarray, n: int, mode: str) -> np.ndarray:
    v = vec.copy()
    pres, lvl = v[:n], v[n:]
    if mode == "oracle":
        return v
    if mode == "no-condition":                       # all-zero conditioning maps
        return np.zeros_like(v)
    if mode == "wrong-type(rotated)":                # presence/levels assigned to the wrong noise type
        return np.concatenate([np.roll(pres, 1), np.roll(lvl, 1)])
    if mode == "all-types-assumed":                  # every type declared present at the true mean level
        return np.concatenate([np.ones(n), np.where(pres > 0, lvl, 0.5)])
    if mode == "level=0.5(const)":
        return np.concatenate([pres, 0.5 * pres])
    if mode.startswith("level"):
        d = float(mode[5:])
        return np.concatenate([pres, np.clip(lvl + d * pres, 0, 1) * pres])
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segy", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--estimator")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-scenario", type=int, default=24)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--ddim", choices=["legacy", "standard"])
    ap.add_argument("--guidance", type=float)
    ap.add_argument("--n-avg", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    out = ensure_dir(a.out)
    den = Denoiser(a.model, steps=a.steps, ddim=a.ddim, guidance=a.guidance, n_avg=a.n_avg)
    cfg = den.cfg
    seed_everything(cfg.eval_seed)
    d = prepare_data(a.segy, cfg)
    test = PatchDataset(d["sec"], d["index"]["test"], cfg, fixed_noise=True, seed=cfg.eval_seed)
    scen = [s for s in quick_scenarios()]
    samples = build_eval_set(test, scen, a.n_per_scenario, cfg.eval_seed)
    noisy = np.stack([s["noisy"] for s in samples])
    clean = np.stack([s["clean"] for s in samples])
    n = len(cfg.noise_types)
    vecs = np.stack([cond_vector(s["spec"], cfg) for s in samples])
    H, W = cfg.patch_hw
    modes = ["oracle", "level-0.50", "level-0.25", "level+0.25", "level+0.50", "level=0.5(const)",
             "wrong-type(rotated)", "all-types-assumed", "no-condition"]
    conds = {m: np.stack([cond_from_vector(perturb(v, n, m), H, W) for v in vecs]) for m in modes}
    est_stats = None
    if a.estimator:
        est = EstimatorWrapper(a.estimator)
        ev = est.estimate(noisy)
        conds["estimated"] = np.stack([cond_from_vector(v, H, W) for v in ev])
        pres_true, pres_est = vecs[:, :n] > 0.5, ev[:, :n] > 0.5
        lvl_err = np.abs(ev[:, n:] - vecs[:, n:])[pres_true & pres_est]
        est_stats = {"presence_accuracy_per_type": (pres_true == pres_est).mean(0).tolist(),
                     "exact_type_set_accuracy": float((pres_true == pres_est).all(1).mean()),
                     "level_MAE_when_correct": float(lvl_err.mean()) if len(lvl_err) else float("nan")}
        print("[ESTIMATOR]", est_stats)
        modes.append("estimated")

    res = defaultdict(list)
    for m in modes:
        print(f"[SENS] {m}")
        y = den.denoise(noisy, conds[m], seed=cfg.eval_seed, batch=a.batch)
        for i, s in enumerate(samples):
            res[(s["scenario"], m)].append(all_metrics(clean[i], y[i])["PSNR"])
    for i, s in enumerate(samples):
        res[(s["scenario"], "noisy-input")].append(all_metrics(clean[i], noisy[i])["PSNR"])
    names = [s["name"] for s in scen]
    cols = ["noisy-input"] + modes
    with open(out / "sensitivity_PSNR.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario"] + cols)
        for sc in names + ["MEAN"]:
            if sc == "MEAN":
                w.writerow(["MEAN"] + [f"{np.mean([np.mean(res[(s, c)]) for s in names]):.2f}" for c in cols])
            else:
                w.writerow([sc] + [f"{np.mean(res[(sc, c)]):.2f}±{np.std(res[(sc, c)]):.2f}" for c in cols])
    print((out / "sensitivity_PSNR.csv").read_text())
    if est_stats:
        import json
        json.dump(est_stats, open(out / "estimator_accuracy.json", "w"), indent=2)


if __name__ == "__main__":
    main()
