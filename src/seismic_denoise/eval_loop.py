from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .baselines_fx import fx_decon_denoise, fx_median_denoise
from .config import RunConfig
from .diffusion import Diffusion, ddim_sample
from .metrics import ssim_torch
from .model_unet import ResUNet
from .noise import add_mixed_noise_with_cond
from .plotting import save_report5
from .utils import mse_np, psnr_np, get_device


def _metrics_dict(clean: np.ndarray, pred: np.ndarray, device: torch.device) -> Dict[str, float]:
    ps = psnr_np(clean, pred)
    ms = mse_np(clean, pred)

    ct = torch.from_numpy(clean[None, None, ...]).to(device)
    pt = torch.from_numpy(pred[None, None, ...]).to(device)
    ss = ssim_torch(ct, pt, data_range=2.0)

    return {"PSNR": float(ps), "MSE": float(ms), "SSIM": float(ss)}


def _score_for_ranking(m: Dict[str, float]) -> float:
    # Composite score used only for ranking "best examples"
    return float(m["PSNR"] + 15.0 * m["SSIM"] - 50.0 * m["MSE"])


def build_model_and_diffusion(cfg: RunConfig, device: torch.device):
    in_ch = 1 + (2 + cfg.cond_ch)
    model = ResUNet(in_ch=in_ch, cfg=cfg).to(device)
    model = model.to(memory_format=torch.channels_last)

    ema_model = None
    if cfg.ema_enabled:
        import copy
        ema_model = copy.deepcopy(model).to(device)
        ema_model = ema_model.to(memory_format=torch.channels_last)
        for p in ema_model.parameters():
            p.requires_grad_(False)

    diff = Diffusion(T=cfg.t_steps, device=device)
    return model, ema_model, diff


@torch.no_grad()
def export_topk_from_eval(
    ckpt_path: Path,
    patches_val: List[np.ndarray],
    out_dir: Path,
    cfg: RunConfig,
    device: torch.device | None = None,
) -> Tuple[Path, Path]:
    """
    Evaluate cfg.eval_n_patches validation patches, save:
      - eval100_metrics.csv
      - eval100_summary.txt
      - TOPK report images
    """
    ckpt_path = Path(ckpt_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = device or get_device()

    # load models
    model, ema_model, diff = build_model_and_diffusion(cfg, device)
    sd = torch.load(str(ckpt_path), map_location=device)

    model.load_state_dict(sd["model"])
    model.eval()

    if cfg.ema_enabled and (sd.get("ema") is not None) and (ema_model is not None):
        ema_model.load_state_dict(sd["ema"])
        ema_model.eval()

    used_model = ema_model if (cfg.ema_enabled and ema_model is not None) else model

    # choose deterministic subset
    rng = np.random.RandomState(cfg.eval_seed)
    if len(patches_val) < cfg.eval_n_patches:
        raise RuntimeError(f"Not enough validation patches: {len(patches_val)} < {cfg.eval_n_patches}")

    idxs = rng.choice(len(patches_val), size=cfg.eval_n_patches, replace=False)

    results: List[Dict] = []

    for j, vidx in enumerate(tqdm(idxs, desc="eval")):
        clean_raw = patches_val[int(vidx)]

        # deterministic noisy instance per j
        rngj = np.random.RandomState(cfg.eval_seed + 1000 + j)
        clean, noisy, info, cond = add_mixed_noise_with_cond(clean_raw, rngj, cfg)

        noisy_t = torch.from_numpy(noisy[None, None, ...]).to(device)
        mask_t = torch.ones_like(noisy_t)
        cond_t = torch.from_numpy(cond[None, ...]).to(device)  # (1,cond_ch,H,W)
        cond_full = torch.cat([noisy_t, mask_t, cond_t], dim=1)  # (1,2+cond_ch,H,W)

        x_rec = ddim_sample(
            used_model,
            diff,
            cond_full=cond_full,
            shape=noisy_t.shape,
            cfg=cfg,
        ).clamp(-1, 1)

        diff_out = x_rec[0, 0].detach().cpu().numpy().astype(np.float32)

        # baselines
        fxm = np.clip(fx_median_denoise(noisy, kx=5), -1.0, 1.0).astype(np.float32)
        fxd = np.clip(fx_decon_denoise(noisy, filt_len=8, eps=1e-3), -1.0, 1.0).astype(np.float32)

        m_noisy = _metrics_dict(clean, noisy, device)
        m_diff = _metrics_dict(clean, diff_out, device)
        m_fxm = _metrics_dict(clean, fxm, device)
        m_fxd = _metrics_dict(clean, fxd, device)

        results.append(
            {
                "j": j,
                "noise_info": info,
                "score": _score_for_ranking(m_diff),
                "noisy": m_noisy,
                "diff": m_diff,
                "fxm": m_fxm,
                "fxd": m_fxd,
                "_clean": clean,
                "_noisy": noisy,
                "_diff": diff_out,
                "_fxm": fxm,
                "_fxd": fxd,
            }
        )

    # save csv
    csv_path = out_dir / "eval100_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "idx",
                "noise_info",
                "score",
                "noisy_PSNR",
                "noisy_MSE",
                "noisy_SSIM",
                "diff_PSNR",
                "diff_MSE",
                "diff_SSIM",
                "fxm_PSNR",
                "fxm_MSE",
                "fxm_SSIM",
                "fxd_PSNR",
                "fxd_MSE",
                "fxd_SSIM",
            ]
        )
        for r in results:
            w.writerow(
                [
                    r["j"],
                    r["noise_info"],
                    f"{r['score']:.6f}",
                    f"{r['noisy']['PSNR']:.6f}",
                    f"{r['noisy']['MSE']:.8e}",
                    f"{r['noisy']['SSIM']:.6f}",
                    f"{r['diff']['PSNR']:.6f}",
                    f"{r['diff']['MSE']:.8e}",
                    f"{r['diff']['SSIM']:.6f}",
                    f"{r['fxm']['PSNR']:.6f}",
                    f"{r['fxm']['MSE']:.8e}",
                    f"{r['fxm']['SSIM']:.6f}",
                    f"{r['fxd']['PSNR']:.6f}",
                    f"{r['fxd']['MSE']:.8e}",
                    f"{r['fxd']['SSIM']:.6f}",
                ]
            )

    def _mean_std(tag: str, key: str):
        arr = np.array([r[tag][key] for r in results], dtype=np.float64)
        return float(arr.mean()), float(arr.std())

    # save txt summary
    txt_path = out_dir / "eval100_summary.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("=== Evaluation on validation patches ===\n")
        f.write(f"count={cfg.eval_n_patches}\n\n")
        for tag in ["noisy", "diff", "fxm", "fxd"]:
            m_ps, s_ps = _mean_std(tag, "PSNR")
            m_ms, s_ms = _mean_std(tag, "MSE")
            m_ss, s_ss = _mean_std(tag, "SSIM")
            f.write(f"[{tag}]\n")
            f.write(f"PSNR mean={m_ps:.4f}  std={s_ps:.4f}\n")
            f.write(f"MSE  mean={m_ms:.6e} std={s_ms:.6e}\n")
            f.write(f"SSIM mean={m_ss:.4f}  std={s_ss:.4f}\n\n")

    # top-k plots
    results_sorted = sorted(results, key=lambda r: r["score"], reverse=True)
    top = results_sorted[: cfg.topk_plots]

    for k, r in enumerate(top):
        out_png = out_dir / f"TOP{k+1:02d}_DiffPSNR{r['diff']['PSNR']:.2f}_SSIM{r['diff']['SSIM']:.3f}.png"
        save_report5(
            r["_clean"],
            r["_noisy"],
            r["_diff"],
            r["_fxm"],
            r["_fxd"],
            out_png=out_png,
            noise_info=r["noise_info"],
            m_noisy=r["noisy"],
            m_diff=r["diff"],
            m_fxm=r["fxm"],
            m_fxd=r["fxd"],
        )

    return csv_path, txt_path
