from __future__ import annotations

import csv
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .baselines import fk_reject, fx_decon, fx_median, median_2d
from .config import RunConfig
from .metrics import all_metrics
from .noise import sample_spec, spec_to_str

SEVERITY = OrderedDict([("low", (0.0, 1 / 3)), ("mid", (1 / 3, 2 / 3)), ("high", (2 / 3, 1.0))])
SHORT = {"gaussian": "G", "impulsive": "I", "coherent": "C"}


def default_scenarios() -> List[dict]:
    sc = []
    for sev, lr in SEVERITY.items():
        sc.append(dict(name=f"gauss_{sev}", types=("gaussian",), level_range=lr, coh_kind=None, group="single"))
    for sev, lr in SEVERITY.items():
        sc.append(dict(name=f"impulsive_{sev}", types=("impulsive",), level_range=lr, coh_kind=None, group="single"))
    for sev, lr in SEVERITY.items():
        sc.append(dict(name=f"coh-sinusoid_{sev}", types=("coherent",), level_range=lr, coh_kind="sinusoid", group="single"))
    for sev, lr in SEVERITY.items():
        sc.append(dict(name=f"coh-groundroll_{sev}", types=("coherent",), level_range=lr, coh_kind="groundroll", group="single"))
    for sev in ("mid", "high"):
        lr = SEVERITY[sev]
        for nm, ty in (("G+I", ("gaussian", "impulsive")), ("G+C", ("gaussian", "coherent")),
                       ("I+C", ("impulsive", "coherent")), ("G+I+C", ("gaussian", "impulsive", "coherent"))):
            sc.append(dict(name=f"mixed-{nm}_{sev}", types=ty, level_range=lr, coh_kind="groundroll", group="mixed"))
    return sc


def quick_scenarios() -> List[dict]:
    keep = {"gauss_mid", "impulsive_mid", "coh-sinusoid_mid", "coh-groundroll_mid", "mixed-G+C_mid", "mixed-G+I+C_mid"}
    return [s for s in default_scenarios() if s["name"] in keep]


def build_eval_set(ds, scenarios: Sequence[dict], n_per: int, seed: int) -> List[dict]:
    """ds: PatchDataset over the TEST patches.  Same noisy inputs for every method."""
    cfg: RunConfig = ds.cfg
    out = []
    for si, sc in enumerate(scenarios):
        rng0 = np.random.default_rng([seed, si])
        n = min(n_per, len(ds))
        idxs = rng0.choice(len(ds), size=n, replace=False)
        for k, i in enumerate(idxs):
            rng = np.random.default_rng([seed, si, k, 1])
            spec = sample_spec(rng, cfg, sc["types"], sc["level_range"])
            s = ds.sample(int(i), spec=spec, coh_kind=sc["coh_kind"], rng=rng)
            s.update(scenario=sc["name"], group=sc["group"], k=k, patch=int(i), t0=int(ds.index[i][0]),
                     x0=int(ds.index[i][1]), shot=int(ds.index[i][2]), coh_kind=sc["coh_kind"])
            out.append(s)
    return out


def baseline_methods(cfg: RunConfig) -> "OrderedDict[str, Callable]":
    """name -> fn(noisy (H,W)) -> denoised (H,W).  Parameters are fixed and documented in the paper."""
    return OrderedDict([
        ("fx-median(k=5)", lambda x: fx_median(x, kx=5)),
        ("fx-decon(L=8)", lambda x: fx_decon(x, filt_len=8, eps=1e-3)),
        ("median2D(3x3)", lambda x: median_2d(x, 3)),
        ("fk-reject", lambda x: fk_reject(x, cfg.dt_s, cfg.dx_m)),
    ])


def run_all(samples: List[dict], cfg: RunConfig, models: Dict[str, object], batch: int = 16, seed: int = 0,
            cond_fn: Optional[Callable[[List[dict]], np.ndarray]] = None, with_baselines: bool = True, verbose: bool = True):
    """Returns outputs {method: (N,H,W)} and per-sample metric rows."""
    from tqdm import tqdm
    noisy = np.stack([s["noisy"] for s in samples])
    clean = np.stack([s["clean"] for s in samples])
    cond = np.stack([s["cond"] for s in samples]) if cond_fn is None else cond_fn(samples)
    outs: "OrderedDict[str, np.ndarray]" = OrderedDict()
    outs["noisy"] = noisy
    if with_baselines:
        for name, fn in baseline_methods(cfg).items():
            if verbose:
                print(f"[EVAL] {name}")
            outs[name] = np.stack([fn(x) for x in tqdm(noisy, leave=False)]).astype(np.float32)
    for name, den in models.items():
        if verbose:
            print(f"[EVAL] {name}")
        outs[name] = den.denoise(noisy, cond, seed=seed, batch=batch)
    rows = []
    for mname, arr in outs.items():
        for n, s in enumerate(samples):
            m = all_metrics(clean[n], arr[n])
            rows.append(dict(scenario=s["scenario"], group=s["group"], k=s["k"], patch=s["patch"], shot=s["shot"],
                             spec=spec_to_str(s["spec"]), method=mname, **m))
    return outs, rows, clean, noisy


def write_rows(rows: List[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows: List[dict], methods: Sequence[str], scenarios: Sequence[str]) -> Dict:
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for key in ("PSNR", "SSIM"):
            agg[(r["scenario"], r["method"])][key].append(r[key])
            agg[("ALL (macro)", r["method"])][key + "_all"].append(r[key])
            agg[(f"[{r['group']}]", r["method"])][key + "_all"].append(r[key])
    return agg


def markdown_table(rows: List[dict], methods: Sequence[str], scenarios: Sequence[str], metric: str = "PSNR") -> str:
    by = defaultdict(list)
    for r in rows:
        by[(r["scenario"], r["method"])].append(r[metric])
    groups = defaultdict(list)
    for r in rows:
        groups[(r["group"], r["method"])].append(r[metric])
    head = "| scenario | " + " | ".join(methods) + " |\n|" + "---|" * (len(methods) + 1) + "\n"
    body = ""
    for sc in scenarios:
        cells = []
        for m in methods:
            v = np.array(by[(sc, m)])
            cells.append(f"{v.mean():.2f} ± {v.std():.2f}" if len(v) else "-")
        body += f"| {sc} | " + " | ".join(cells) + " |\n"
    for g in ("single", "mixed"):
        cells = []
        for m in methods:
            v = np.array(groups[(g, m)])
            cells.append(f"{v.mean():.2f} ± {v.std():.2f}" if len(v) else "-")
        body += f"| **ALL {g}** | " + " | ".join(cells) + " |\n"
    return head + body
