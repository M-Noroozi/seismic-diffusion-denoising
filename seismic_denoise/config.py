from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields
from typing import Dict, Tuple, get_type_hints


@dataclass
class RunConfig:
    # ------------------------------------------------------------------ data / geometry
    patch_hw: Tuple[int, int] = (256, 120)          # (time samples, traces)
    stride_hw: Tuple[int, int] = (128, 60)          # TRAIN patch stride (overlap allowed: all patches come from train shots only)
    eval_stride_hw: Tuple[int, int] = (256, 120)    # VAL/TEST patches are NON-overlapping
    traces_per_shot: int = 1201                     # only used if the FFID header cannot split the shots
    split_fracs: Tuple[float, float, float] = (0.8, 0.1, 0.1)   # train / val / test, contiguous blocks of SHOTS
    split_gap_shots: int = 2                        # shots discarded between blocks (neighbouring shots illuminate the same subsurface)
    dt_s: float = 0.008                             # overwritten from the SEGY header when available
    dx_m: float = 12.5                              # receiver spacing (CHECK against your survey)

    # patch filtering (identical to the original paper)
    energy_min_meanabs: float = 0.03
    dead_trace_abs_mean_th: float = 0.005
    dead_trace_max_frac: float = 0.25
    near_zero_col_abs_mean_th: float = 0.002
    near_zero_col_max_frac: float = 0.20
    norm_percentile: float = 99.5                   # per-patch scale v = percentile(|noisy|, q)  (NO clean information)

    # ------------------------------------------------------------------ training
    batch_size: int = 6
    lr: float = 2e-4
    epochs: int = 20
    patience: int = 5
    grad_clip: float = 1.0
    train_patches_per_epoch: int = 0                # 0 = all training patches every epoch
    num_workers: int = 0
    ema_warmup: bool = True

    # ------------------------------------------------------------------ diffusion / model
    model_kind: str = "diffusion"                   # "diffusion" | "regression" (plain residual U-Net baseline)
    t_steps: int = 1000
    steps_sampling: int = 120
    ddim_variant: str = "legacy"                    # "legacy" (original code) | "standard"
    zero_terminal_snr: bool = False
    guide_eval: float = 1.5
    p_uncond: float = 0.10
    ema_enabled: bool = True
    ema_decay: float = 0.999
    base_ch: int = 48
    ax_heads: int = 2
    use_axial: bool = True
    use_noise_cond: bool = True

    # ------------------------------------------------------------------ losses (ablation switches)
    rec_weight: float = 1.0
    lambda_spec: float = 0.03
    tv_lambda: float = 0.005
    ms_enabled: bool = True
    ms_weight: float = 0.35

    # ------------------------------------------------------------------ noise model
    noise_types: Tuple[str, ...] = ("gaussian", "impulsive", "coherent")
    noise_mix_probs: Dict[str, float] = field(default_factory=lambda: {"gaussian": 0.35, "impulsive": 0.15, "coherent": 0.50})
    p_mixed: float = 0.4                            # probability that a TRAINING sample has >=2 superimposed noise types
    gauss_snr_range: Tuple[float, float] = (5.0, 15.0)     # dB, level 0 -> 15 dB, level 1 -> 5 dB
    imp_p_range: Tuple[float, float] = (0.001, 0.01)
    coh_amp_range: Tuple[float, float] = (0.3, 1.0)
    coherent_model: str = "both"                    # "sinusoid" | "groundroll" | "both"
    p_groundroll: float = 0.5                       # used when coherent_model == "both"
    sin_f_range: Tuple[float, float] = (3.0, 15.0)  # cycles per patch (original paper)
    gr_f_range: Tuple[float, float] = (2.0, 25.0)   # Hz, band of the synthetic ground roll
    gr_fc_range: Tuple[float, float] = (6.0, 14.0)  # Hz, dominant frequency
    gr_vhi_range: Tuple[float, float] = (800.0, 1500.0)   # m/s, phase velocity at the low-frequency end
    gr_vlo_range: Tuple[float, float] = (300.0, 700.0)    # m/s, phase velocity at the high-frequency end
    gr_disp_hz: float = 10.0                        # dispersion scale (Hz)
    gr_decay_len_range: Tuple[float, float] = (400.0, 2500.0)  # m, amplitude decay with distance

    # ------------------------------------------------------------------ evaluation
    seed: int = 123
    eval_seed: int = 2025

    def __post_init__(self):
        # JSON / torch round-trips turn tuples into lists
        hints = get_type_hints(RunConfig)
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, list) and str(hints[f.name]).startswith("typing.Tuple"):
                setattr(self, f.name, tuple(v))

    @property
    def cond_ch(self) -> int:
        """presence (one per type) + level (one per type)"""
        return 2 * len(self.noise_types)

    @property
    def n_in_cond(self) -> int:
        return self.cond_ch if self.use_noise_cond else 0

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


# ----------------------------------------------------------------------------- experiments
# Each entry overrides RunConfig fields. "full" is the proposed model.
EXPERIMENTS: Dict[str, dict] = {
    "full": {},
    # --- ablations of the proposed diffusion model
    "abl_nocond": {"use_noise_cond": False},
    "abl_noaxial": {"use_axial": False},
    "abl_nospec": {"lambda_spec": 0.0},
    "abl_notv": {"tv_lambda": 0.0},
    "abl_noms": {"ms_enabled": False},
    "abl_noaux": {"rec_weight": 0.0, "lambda_spec": 0.0, "tv_lambda": 0.0, "ms_enabled": False},
    "abl_nocfg": {"p_uncond": 0.0, "guide_eval": 1.0},
    # --- fixed sampler / schedule (zero terminal SNR, standard DDIM)
    "full_zsnr": {"zero_terminal_snr": True, "ddim_variant": "standard"},
    # --- learning-based baselines (same backbone, trained directly, no diffusion)
    "unet": {"model_kind": "regression"},
    "unet_nocond": {"model_kind": "regression", "use_noise_cond": False},
    # --- reproduces the original paper's training distribution (single noise type per patch)
    "orig_single": {"p_mixed": 0.0, "coherent_model": "sinusoid"},
}


def make_config(exp: str = "full", **overrides) -> RunConfig:
    if exp not in EXPERIMENTS:
        raise KeyError(f"unknown experiment {exp!r}; choose from {sorted(EXPERIMENTS)}")
    d = dict(EXPERIMENTS[exp])
    d.update({k: v for k, v in overrides.items() if v is not None})
    return RunConfig(**d)
