from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import RunConfig


def spectral_l1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """L1 distance of log-amplitude spectra along the time axis. x,y: (B,1,H,W)."""
    x, y = x.squeeze(1).float(), y.squeeze(1).float()
    nfft = 1 << (x.shape[1] - 1).bit_length()
    X = torch.fft.rfft(x, n=nfft, dim=1)
    Y = torch.fft.rfft(y, n=nfft, dim=1)
    return F.l1_loss(torch.log(torch.clamp(X.abs(), 1e-8)), torch.log(torch.clamp(Y.abs(), 1e-8)))


def total_variation(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def _terms(x0: torch.Tensor, tgt: torch.Tensor, cfg: RunConfig) -> torch.Tensor:
    loss = x0.new_zeros(()).float()
    if cfg.rec_weight > 0:
        loss = loss + cfg.rec_weight * F.l1_loss(x0.float(), tgt.float())
    if cfg.lambda_spec > 0:
        loss = loss + cfg.lambda_spec * spectral_l1(x0, tgt)
    if cfg.tv_lambda > 0:
        loss = loss + cfg.tv_lambda * total_variation(x0)
    return loss


def aux_losses(x0: torch.Tensor, tgt: torch.Tensor, cfg: RunConfig) -> torch.Tensor:
    """L1 reconstruction + spectral + TV, plus the same terms on the x2 average-pooled signals (weight ms_weight).
    Terms with weight 0 are skipped, which implements the ablations."""
    loss = _terms(x0, tgt, cfg)
    if cfg.ms_enabled:
        loss = loss + cfg.ms_weight * _terms(F.avg_pool2d(x0, 2, 2), F.avg_pool2d(tgt, 2, 2), cfg)
    return loss
