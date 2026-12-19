"""Recompute metrics from saved evaluation arrays with and without DC correction.

python scripts/postprocess_dc.py --eval results/final [--methods full unet ...]

DC correction = subtract each output patch's own mean (uses NO clean information).  Applied identically to every
method, so comparisons stay fair.  Writes into <eval>/dc/: per_sample_dc.csv (raw + dc rows), summary_PSNR_dc.md,
summary_SSIM_dc.md, paired_deltas_dc.csv (paired dPSNR/dSSIM with bootstrap 95% CI for the most important pairs).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seismic_denoise.evalutil import markdown_table, write_rows
from seismic_denoise.metrics import all_metrics
from seismic_denoise.utils import ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--methods", nargs="*")
    a = ap.parse_args()
    ev = Path(a.eval)
    cfg = json.load(open(ev / "eval_config.json"))
    arr_dir = ev / "arrays"
    clean = np.load(arr_dir / "clean.npy")
    meta = list(csv.DictReader(open(ev / "meta.csv")))
    old = list(csv.DictReader(open(ev / "per_sample.csv")))
    group = {(r["scenario"], int(r["k"])): r["group"] for r in old}
    methods = a.methods or [m for m in cfg["methods"]]
    out = ensure_dir(ev / "dc")
    rows = []
    for m in methods:
        f = arr_dir / (m.replace("/", "_") + ".npy")
        if not f.exists():
            print("[skip]", m); continue
        x = np.load(f)
        for variant, y in (("raw", x), ("dc", x - x.mean((1, 2), keepdims=True))):
            name = m if variant == "raw" else m + "+dc"
            for n, mt in enumerate(meta):
                sc, k = mt["scenario"], int(mt["k"])
                rows.append(dict(scenario=sc, group=group[(sc, k)], k=k, method=name, **all_metrics(clean[n], y[n])))
        print("[DC]", m)
    write_rows(rows, out / "per_sample_dc.csv")
    names = list(dict.fromkeys(m["scenario"] for m in meta))
    allm = list(dict.fromkeys(r["method"] for r in rows))
    for met in ("PSNR", "SSIM"):
        md = markdown_table([r for r in rows if r["method"].endswith("+dc") or "+dc" not in r["method"]], allm, names, met)
        (out / f"summary_{met}_dc.md").write_text(md)

    # paired deltas with bootstrap CI
    idx = {}
    for r in rows:
        idx.setdefault(r["method"], {})[(r["scenario"], r["k"])] = (r["PSNR"], r["SSIM"], r["group"])
    keys = sorted(next(iter(idx.values())).keys())
    rng = np.random.default_rng(0)

    def ci(x):
        x = np.asarray(x); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), float((x > 0).mean())

    pairs = [("full+dc", "unet+dc"), ("full+dc", "abl_nocond+dc"), ("full+dc", "abl_noaxial+dc"), ("full+dc", "abl_noaux+dc"),
             ("full+dc", "fk-reject"), ("full+dc", "noisy"), ("full+dc", "full"), ("full[est-cond]+dc", "full+dc"),
             ("unet+dc", "unet_nocond+dc")]
    drows = []
    for grp in ("single", "mixed", "all"):
        ks = [k for k in keys if grp == "all" or idx["noisy"][k][2] == grp]
        for x, y in pairs:
            if x not in idx or y not in idx:
                continue
            for j, met in ((0, "PSNR"), (1, "SSIM")):
                d = [idx[x][k][j] - idx[y][k][j] for k in ks]
                m_, lo, hi, w = ci(d)
                drows.append(dict(group=grp, metric=met, a=x, b=y, mean_delta=round(m_, 4), ci_lo=round(lo, 4),
                                  ci_hi=round(hi, 4), frac_a_better=round(w, 3)))
    if drows:
        write_rows(drows, out / "paired_deltas_dc.csv")
    print((out / "summary_PSNR_dc.md").read_text())


if __name__ == "__main__":
    main()
