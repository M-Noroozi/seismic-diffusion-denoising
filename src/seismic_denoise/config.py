from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class RunConfig:
    # Patch config (time, trace)
    patch_hw: Tuple[int, int] = (256, 120)
    stride_hw: Tuple[int, int] = (128, 60)
    train_split: float = 0.9

    # Patch filtering thresholds
    energy_min_meanabs: float = 0.03
    dead_trace_abs_mean_th: float = 0.005
    dead_trace_max_frac: float = 0.25
    near_zero_col_abs_mean_th: float = 0.002
    near_zero_col_max_frac: float = 0.20

    # Training
    batch_size: int = 6
    lr: float = 2e-4
    epochs: int = 20
    patience: int = 5
    grad_clip: float = 1.0

    # Diffusion
    t_steps: int = 1000
    steps_sampling: int = 120
    eta_ddim: float = 0.0
    guide_eval: float = 1.5

    # Noise conditioning
    noise_types: Tuple[str, ...] = ("gaussian", "impulsive", "coherent")

    # Noise ranges
    gauss_snr_range: Tuple[float, float] = (5.0, 15.0)      # dB
    imp_p_range: Tuple[float, float] = (0.001, 0.01)
    coh_amp_range: Tuple[float, float] = (0.3, 1.0)

    # Noise mixing weights (should sum ~1.0)
    noise_mix_probs: Dict[str, float] = None  # set in __post_init__

    # EMA
    ema_enabled: bool = True
    ema_decay: float = 0.999

    # Multi-scale loss
    ms_enabled: bool = True
    ms_weight: float = 0.35

    # Model capacity
    base_ch: int = 48
    ax_heads: int = 2
    use_axial: bool = True

    # Loss weights
    lambda_spec: float = 0.03
    tv_lambda: float = 0.005

    # Classifier-free guidance dropout
    p_uncond: float = 0.10

    # Export/eval
    eval_n_patches: int = 100
    topk_plots: int = 6
    eval_seed: int = 2025

    def __post_init__(self):
        if self.noise_mix_probs is None:
            self.noise_mix_probs = {
                "gaussian": 0.35,
                "impulsive": 0.15,
                "coherent": 0.50,
            }

    @property
    def cond_type_ch(self) -> int:
        return len(self.noise_types)

    @property
    def cond_lvl_ch(self) -> int:
        return 1

    @property
    def cond_ch(self) -> int:
        return self.cond_type_ch + self.cond_lvl_ch
