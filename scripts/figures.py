"""Figures from a finished evaluation: for every scenario the BEST, MEDIAN, WORST (by PSNR of --main) and one RANDOM sample,
so that the paper shows representative AND failure cases.  Also writes selection.csv documenting every pick.

python scripts/figures.py --eval results/main --main full [--show fx-decon(L=8) fk-reject unet full]"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seismic_denoise.plotting import fig_example
from seismic_denoise.utils import ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--main", default="full")
    ap.add_argument("--show", nargs="*")
    ap.add_argument("--scenarios", nargs="*", help="default: all")
    a = ap.parse_args()
    ev = Path(a.eval)
    cfg = json.load(open(ev / "eval_config.json"))
    dt = cfg["dt_s"]
    arr = {p.stem: np.load(p, mmap_mode="r") for p in (ev / "arrays").glob("*.npy")}
    key = {m: m.replace("/", "_") for m in cfg["methods"]}
    meta = list(csv.DictReader(open(ev / "meta.csv")))
    rows = list(csv.DictReader(open(ev / "per_sample.csv")))
    psnr = {(int(r["k"]), r["scenario"]): float(r["PSNR"]) for r in rows if r["method"] == a.main}
    by_sc = defaultdict(list)
    for m in meta:
        by_sc[m["scenario"]].append(int(m["n"]))
    fig_dir = ensure_dir(ev / "figures")
    sel = []
    rng = np.random.default_rng(0)
    for sc, ns in by_sc.items():
        if a.scenarios and sc not in a.scenarios:
            continue
        sc_psnr = np.array([psnr[(int(meta[n]["k"]), sc)] for n in ns])
        order = np.argsort(sc_psnr)
        picks = {"worst": ns[order[0]], "median": ns[order[len(ns) // 2]], "best": ns[order[-1]],
                 "random": ns[int(rng.integers(len(ns)))]}
        for tag, n in picks.items():
            outs = {m: np.asarray(arr[key[m]][n]) for m in cfg["methods"] if m != "noisy"}
            out_png = fig_dir / f"{sc}__{tag}__n{n:04d}.png"
            fig_example(np.asarray(arr["clean"][n]), np.asarray(arr["noisy"][n]), outs, out_png,
                        f"{sc} | {tag} | {meta[n]['spec']} | shot {meta[n]['shot']}", dt, a.main, a.show)
            sel.append(dict(scenario=sc, pick=tag, n=n, psnr_main=float(psnr[(int(meta[n]['k']), sc)]), spec=meta[n]["spec"]))
        print("[FIG]", sc)
    with open(fig_dir / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sel[0].keys()))
        w.writeheader()
        w.writerows(sel)


if __name__ == "__main__":
    main()
