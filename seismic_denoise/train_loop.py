from __future__ import annotations

import copy
import csv
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from .config import RunConfig
from .diffusion import Diffusion
from .losses import aux_losses
from .model_unet import ResUNet, in_channels
from .utils import get_amp_ctx, get_device, get_grad_scaler


def build_model(cfg: RunConfig, device: torch.device) -> nn.Module:
    return ResUNet(in_channels(cfg), cfg).to(device).to(memory_format=torch.channels_last)


def stack_cond(noisy: torch.Tensor, cond: torch.Tensor, cfg: RunConfig) -> torch.Tensor:
    """[noisy, cond?] -> network conditioning stack."""
    return torch.cat([noisy, cond], 1) if cfg.use_noise_cond else noisy


@torch.no_grad()
def ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def compute_loss(model, diff: Optional[Diffusion], noisy, cond, tgt, cfg: RunConfig, train: bool,
                 gen: Optional[torch.Generator] = None):
    B = tgt.size(0)
    dev = tgt.device
    xc = stack_cond(noisy, cond, cfg)
    if cfg.model_kind == "regression":
        t0 = torch.zeros(B, dtype=torch.long, device=dev)
        pred = (noisy + model(xc, t0)).clamp(-1, 1)
        return F.mse_loss(pred.float(), tgt.float()) + aux_losses(pred, tgt, cfg)

    if train and cfg.p_uncond > 0:
        drop = (torch.rand(B, device=dev) < cfg.p_uncond).float().view(-1, 1, 1, 1)
        xc = xc * (1.0 - drop)
    t = torch.randint(0, diff.T, (B,), device=dev, generator=gen).long()
    eps = torch.randn(tgt.shape, device=dev, generator=gen)
    x_t = diff.q_sample(tgt, t, eps)
    v_pr = model(torch.cat([x_t, xc], 1), t)
    v_tg = diff.v_from_eps_x0(t, eps, tgt)
    x0 = diff.x0_from_v_xt(t, v_pr, x_t).clamp(-1, 1)
    return F.mse_loss(v_pr.float(), v_tg.float()) + aux_losses(x0, tgt, cfg)


def train(cfg: RunConfig, tr_ds, va_ds, run_dir: Path, device: Optional[torch.device] = None) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(run_dir / "config.json")
    ckpt_path = run_dir / "best.pth"
    device = device or get_device()
    amp_ctx, scaler = get_amp_ctx(device), get_grad_scaler(device)

    model = build_model(cfg, device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] kind={cfg.model_kind} params={n_par/1e6:.2f}M in_ch={in_channels(cfg)} cond={cfg.use_noise_cond} axial={cfg.use_axial}")
    ema = copy.deepcopy(model).requires_grad_(False) if cfg.ema_enabled else None
    diff = Diffusion(cfg.t_steps, device, cfg.zero_terminal_snr) if cfg.model_kind == "diffusion" else None
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=3, factor=0.5)

    n_per_epoch = cfg.train_patches_per_epoch if cfg.train_patches_per_epoch > 0 else len(tr_ds)
    sampler = RandomSampler(tr_ds, replacement=False, num_samples=min(n_per_epoch, len(tr_ds)))
    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                           pin_memory=(device.type == "cuda"), drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                           pin_memory=(device.type == "cuda"))

    best, bad, step = float("inf"), 0, 0
    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr", "minutes"])
    t_start = time.time()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        run = 0.0
        for noisy, cond, tgt in tqdm(tr_loader, desc=f"train {ep}/{cfg.epochs}", leave=False):
            noisy, cond, tgt = [x.to(device).to(memory_format=torch.channels_last) for x in (noisy, cond, tgt)]
            with amp_ctx:
                loss = compute_loss(model, diff, noisy, cond, tgt, cfg, train=True)
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
            step += 1
            if ema is not None:
                d = min(cfg.ema_decay, (1 + step) / (10 + step)) if cfg.ema_warmup else cfg.ema_decay
                ema_update(ema, model, d)
            run += float(loss.item())
        tr_loss = run / max(1, len(tr_loader))

        # ---- validation (VAL shots; fixed t / noise draws so the curve is comparable between epochs)
        model.eval()
        gen = torch.Generator(device=device)
        gen.manual_seed(1234)
        vloss, nb = 0.0, 0
        with torch.no_grad(), amp_ctx:
            for noisy, cond, tgt in va_loader:
                noisy, cond, tgt = [x.to(device).to(memory_format=torch.channels_last) for x in (noisy, cond, tgt)]
                vloss += float(compute_loss(model, diff, noisy, cond, tgt, cfg, train=False, gen=gen).item())
                nb += 1
        vloss /= max(1, nb)
        sched.step(vloss)
        mins = (time.time() - t_start) / 60
        print(f"Epoch {ep:02d}/{cfg.epochs} | train {tr_loss:.5f} | val {vloss:.5f} | {mins:.1f} min")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{tr_loss:.6f}", f"{vloss:.6f}", f"{opt.param_groups[0]['lr']:.2e}", f"{mins:.2f}"])

        if vloss < best:
            best, bad = vloss, 0
            torch.save({"cfg": asdict(cfg),
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "ema": {k: v.detach().cpu() for k, v in ema.state_dict().items()} if ema is not None else None,
                        "epoch": ep, "val_loss": vloss}, ckpt_path)
            print(f"  saved best -> {ckpt_path}")
        else:
            bad += 1
            if bad >= cfg.patience:
                print("  early stopping")
                break
    return ckpt_path
