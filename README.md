# seismic-diffusion-denoising
Diffusion-based seismic denoising
# Seismic Diffusion Denoising (BP2004-style SEGY)

This repository contains a diffusion-based denoising pipeline for seismic shot gathers / sections:
- Patch extraction (strict, no padding) + filtering
- Noise synthesis with conditioning (noise type + level)
- Diffusion model (ResUNet + optional axial attention)
- EMA weights for stable sampling
- Baselines: f-x median / f-x decon
- Evaluation on a deterministic subset of validation patches + export TOP-K figures

## Project structure

- `src/seismic_denoise/` : core library (data, noise, diffusion, model, training, evaluation, plotting)
- `scripts/train.py` : training entry point
- `scripts/eval.py` : evaluation entry point

## Datasets
Synthetic Data — BP 2004 Benchmark Dataset
To provide a controlled experimental setup and evaluate the proposed conditional diffusion framework, synthetic experiments were conducted using the BP 2004 Benchmark dataset (Billette & Brandsberg-Dahl, 2005).
This dataset contains realistic synthetic seismic shot gathers with complex wave phenomena, while offering a fully controlled ground truth.

Official description (SEG Wiki):
https://wiki.seg.org/wiki/2004_BP_velocity_benchmark
Reference:
Billette, F., & Brandsberg-Dahl, S. (2005). The 2004 BP velocity benchmark. SEG Annual Meeting.
Note: The dataset is publicly available for research and educational use. Please follow the terms specified by SEG.



## Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
# source .venv/bin/activate

pip install -r requirements.txt

