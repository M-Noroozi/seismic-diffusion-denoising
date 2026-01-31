from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import RunConfig
from .diffusion import Diffusion
from .model_unet import ResUNet
from .utils import get_amp_ctx, get_device, get_grad_scaler


@torch.no_grad()
def ema_update(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    msd = model.state_dict()
    esd = ema_model.state_dict()
    for k in esd.keys():
        if k in msd:
            esd[k].mul_(decay).add_(msd[k].detach(), alpha=(1.0 - decay))
    ema_model.load_state_dict(esd, strict=True)


def copy_model(model: nn.Module) -> nn.Module:
    import copy
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def spectral_l1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    x,y: (B,1,H,W) in [-1,1]
    Compute log amplitude L1 in time-frequency (rFFT along time axis).
    """
    x = x.squeeze(1)
    y = y.squeeze(1)
    nfft = 1 << (x.shape[1] - 1).bit_length()
    X = torch.fft.rfft(x, n=nfft, dim=1)
    Y = torch.fft.rfft(y, n=nfft, dim=1)
    sx = torch.log(torch.clamp(torch.abs(X), 1e-8))
    sy = torch.log(torch.clamp(torch.abs(Y), 1e-8))
    return F.l1_loss(sx, sy)


def total_variation(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def multiscale_losses(x0_pr: torch.Tensor, tgt: torch.Tensor, cfg: RunConfig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_d = F.avg_pool2d(x0_pr, kernel_size=2, stride=2)
    y_d = F.avg_pool2d(tgt, kernel_size=2, stride=2)

    l_rec = F.l1_loss(x_d, y_d)
    l_spc = spectral_l1(x_d, y_d) * cfg.lambda_spec
    l_tv = total_variation(x_d) * cfg.tv_lambda
    return l_rec, l_spc, l_tv


def build_model_and_diffusion(cfg: RunConfig, device: torch.device):
    # x_t (1) + cond_full(noisy+mask+cond)= (2+cond_ch)
    in_ch = 1 + (2 + cfg.cond_ch)  # 3 + cond_ch
    model = ResUNet(in_ch=in_ch, cfg=cfg).to(device)

    # channels_last can help on CUDA; safe on CPU too
    model = model.to(memory_format=torch.channels_last)

    ema_model = None
    if cfg.ema_enabled:
        ema_model = copy_model(model).to(device)
        ema_model = ema_model.to(memory_format=torch.channels_last)

    diff = Diffusion(T=cfg.t_steps, device=device)
    return model, ema_model, diff


def train_with_loaders(
    tr_loader: DataLoader,
    va_loader: DataLoader,
    run_dir: Path,
    cfg: RunConfig,
    device: Optional[torch.device] = None,
) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "bp2004_denoise_diffusion_v3.pth"

    device = device or get_device()
    amp_ctx = get_amp_ctx(device)
    scaler = get_grad_scaler(device)

    model, ema_model, diff = build_model_and_diffusion(cfg, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=3, factor=0.5)

    best = float("inf")
    patience_ctr = 0

    for ep in range(1, cfg.epochs + 1):
        model.train()
        run_loss = 0.0

        for inp, tgt in tqdm(tr_loader, desc=f"train {ep}/{cfg.epochs}", leave=True):
            inp = inp.to(device).to(memory_format=torch.channels_last)  # (B,2+cond_ch,H,W)
            tgt = tgt.to(device).to(memory_format=torch.channels_last)  # (B,1,H,W)

            B = tgt.size(0)
            noisy = inp[:, 0:1]
            mask = inp[:, 1:2]
            cond = inp[:, 2:]  # (B,cond_ch,H,W)

            # classifier-free dropout: drop conditioning for some samples
            with torch.no_grad():
                drop = (torch.rand(B, device=device) < cfg.p_uncond).float().view(-1, 1, 1, 1)
                noisy_eff = noisy * (1.0 - drop)
                mask_eff = mask * (1.0 - drop)
                cond_eff = cond * (1.0 - drop)
                cond_full = torch.cat([noisy_eff, mask_eff, cond_eff], dim=1)  # (B,2+cond_ch,H,W)

            t = torch.randint(0, diff.T, (B,), device=device).long()
            noise = torch.randn_like(tgt)

            with amp_ctx:
                x_t = diff.q_sample(tgt, t, noise)
                x_in = torch.cat([x_t, cond_full], 1)

                v_tgt = diff.v_from_eps_x0(t, noise, tgt)
                v_pr = model(x_in, t)
                x0_pr = diff.x0_from_v_xt(t, v_pr, x_t).clamp(-1, 1)

                l_pred = F.mse_loss(v_pr, v_tgt)
                l_rec = F.l1_loss(x0_pr, tgt)
                l_spc = spectral_l1(x0_pr, tgt) * cfg.lambda_spec
                l_tv = total_variation(x0_pr) * cfg.tv_lambda

                loss = l_pred + l_rec + l_spc + l_tv

                if cfg.ms_enabled:
                    ms_rec, ms_spc, ms_tv = multiscale_losses(x0_pr, tgt, cfg)
                    loss = loss + cfg.ms_weight * (ms_rec + ms_spc + ms_tv)

            opt.zero_grad(set_to_none=True)

            if scaler is not None:
                scaler.scale(loss).backward()
                if cfg.grad_clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()

            if cfg.ema_enabled and ema_model is not None:
                ema_update(ema_model, model, cfg.ema_decay)

            run_loss += float(loss.item())

        tr_loss = run_loss / max(1, len(tr_loader))
        print(f"Epoch {ep:02d}/{cfg.epochs} | Train loss {tr_loss:.6f}")

        # ---- validation ----
        model.eval()
        vloss = 0.0

        with torch.no_grad(), amp_ctx:
            for inp, tgt in tqdm(va_loader, desc=f"valid {ep}/{cfg.epochs}", leave=False):
                inp = inp.to(device).to(memory_format=torch.channels_last)
                tgt = tgt.to(device).to(memory_format=torch.channels_last)

                B = tgt.size(0)
                noisy = inp[:, 0:1]
                mask = inp[:, 1:2]
                cond = inp[:, 2:]
                cond_full = torch.cat([noisy, mask, cond], dim=1)

                t = torch.randint(0, diff.T, (B,), device=device).long()
                noise = torch.randn_like(tgt)

                x_t = diff.q_sample(tgt, t, noise)
                x_in = torch.cat([x_t, cond_full], 1)

                v_tgt = diff.v_from_eps_x0(t, noise, tgt)
                v_pr = model(x_in, t)
                x0_pr = diff.x0_from_v_xt(t, v_pr, x_t).clamp(-1, 1)

                loss_v = (
                    F.mse_loss(v_pr, v_tgt)
                    + F.l1_loss(x0_pr, tgt)
                    + spectral_l1(x0_pr, tgt) * cfg.lambda_spec
                    + total_variation(x0_pr) * cfg.tv_lambda
                )
                if cfg.ms_enabled:
                    ms_rec, ms_spc, ms_tv = multiscale_losses(x0_pr, tgt, cfg)
                    loss_v = loss_v + cfg.ms_weight * (ms_rec + ms_spc + ms_tv)

                vloss += float(loss_v.item())

        vloss /= max(1, len(va_loader))
        print(f"           Val loss  {vloss:.6f}")
        sched.step(vloss)

        if vloss < best:
            best = vloss
            patience_ctr = 0

            payload = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()} if (cfg.ema_enabled and ema_model is not None) else None,
                "config": asdict(cfg),
            }
            torch.save(payload, ckpt_path)
            print(f"Saved best -> {ckpt_path}")
        else:
            patience_ctr += 1
            if patience_ctr >= cfg.patience:
                print("Early stopping.")
                break

    return ckpt_path
