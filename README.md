# Noise-conditioned diffusion seismic denoising — revision code

Code for the revised manuscript *Noise-conditioned diffusion models versus regression and classical filters for seismic denoising* (APPGEO-D-26-00477). This replaces the code of the first submission. Changes that answer the reviewers:

| Reviewer point | What changed |
|---|---|
| Data leakage / no test set | Split is by **shot gathers** (contiguous blocks, 2 shots discarded between blocks): train / val / **test**. Patches never cross a shot. Val/test patches are **non-overlapping**. Normalisation statistics come from **train shots only**. Test shots are untouched until `evaluate.py`. |
| Eq. (6) uses the clean patch | Per-patch scale `v = P99.5(|noisy|)` is computed from the **noisy** patch only (and undone at the output). |
| Noise type / level unknown | `train_estimator.py` trains a small CNN that estimates presence + level of each noise type from the noisy patch. `sensitivity.py` quantifies the effect of wrong / estimated conditions. |
| "Mixed" noise not demonstrated | Training and test samples can superimpose 2–3 noise types (`p_mixed`). Conditioning = presence(3) + level(3). Test scenarios include G+I, G+C, I+C, G+I+C. |
| Coherent noise too simple | `groundroll_noise`: dispersive, dipping, decaying wave-train (moveout + dispersion). Original sinusoid kept as `coh-sinusoid` and reported separately. |
| Noise details missing | Documented in `seismic_denoise/noise.py` (docstring) and `config.py`. |
| Baselines / ablations | Added: plain residual U-Net (same backbone, `unet`, `unet_nocond`), f-k reject, 2-D median; ablations `abl_nocond/noaxial/nospec/notv/noms/noaux/nocfg`. |
| Reproducibility | Architecture/hparams are in `config.py` + saved with every checkpoint (`config.json`). |
| PSNR/SSIM definition | `utils.psnr_np`: peak = 1 (max |amplitude| of the normalised section, which lies in [-1,1]). `metrics.ssim_np`: 11x11 Gaussian window, sigma 1.5, data_range = 2. |
| Per-noise tables, noisy reference | `evaluate.py` writes per-scenario / per-severity tables **with the noisy input row**. |
| Cherry-picked figures | `figures.py` shows BEST / MEDIAN / WORST / RANDOM per scenario and logs the picks. |
| Patch-boundary artefacts | `gather.py` denoises a complete test gather with Hann overlap-add and compares to hard stitching (`--seams`). |

Other fixes: noise is redrawn every time a training patch is requested (before, each patch had one frozen noise
realisation); the constant all-ones "mask" input channel was removed; vectorised f-x baselines (checked equal to the old loops,
`tests/test_core.py`).

## Install
```
pip install -r requirements.txt
python tests/test_core.py          # unit tests
```

## Reproducing the paper

Data: BP 2004 file `shots0601_0800.segy` (200 shots). Split by shot: train 0-156, validation 159-178, test 181-199.
Training budget used for every learned model: `--epochs 15 --patches-per-epoch 4000` (batch 6).

```
python scripts/train.py --segy shots0601_0800.segy --exp full         --out runs/full         --dx 12.5 --epochs 15 --patches-per-epoch 4000
python scripts/train.py --segy shots0601_0800.segy --exp unet         --out runs/unet         --dx 12.5 --epochs 15 --patches-per-epoch 4000
python scripts/train.py --segy shots0601_0800.segy --exp unet_nocond  --out runs/unet_nocond  --dx 12.5 --epochs 15 --patches-per-epoch 4000
python scripts/train.py --segy shots0601_0800.segy --exp abl_nocond   --out runs/abl_nocond   --dx 12.5 --epochs 15 --patches-per-epoch 4000
python scripts/train.py --segy shots0601_0800.segy --exp abl_noaxial  --out runs/abl_noaxial  --dx 12.5 --epochs 15 --patches-per-epoch 4000
python scripts/train.py --segy shots0601_0800.segy --exp abl_noaux    --out runs/abl_noaux    --dx 12.5 --epochs 15 --patches-per-epoch 4000
python scripts/train_estimator.py --segy shots0601_0800.segy --out runs/estimator.pth
```

Final evaluation protocol of the paper (standard DDIM, 40 steps, no guidance, mean of 4 samples; 6 test patches per scenario):

```
python scripts/evaluate.py --segy shots0601_0800.segy --out results/final --estimator runs/estimator.pth \
   --n-per-scenario 6 --ddim standard --guidance 1.0 --n-avg 4 --steps 40 \
   --model full=runs/full/best.pth --model unet=runs/unet/best.pth --model unet_nocond=runs/unet_nocond/best.pth \
   --model abl_nocond=runs/abl_nocond/best.pth --model abl_noaxial=runs/abl_noaxial/best.pth --model abl_noaux=runs/abl_noaux/best.pth
python scripts/sensitivity.py --segy shots0601_0800.segy --model runs/unet/best.pth --estimator runs/estimator.pth --out results/sensitivity_unet
python scripts/figures.py --eval results/final --main full --show "fx-decon(L=8)" fk-reject unet abl_nocond full
python scripts/gather.py  --segy shots0601_0800.segy --model runs/unet_nocond/best.pth --out results/gather_unet_nocond --scenario G+C --level 0.5 --seams
```

Sampler options (evaluation, sensitivity and gather scripts): `--ddim {legacy,standard}`, `--guidance s`, `--n-avg n`, `--steps N`.
`legacy` is the sampler of the first submission, which contains an extra factor in the noise term of the DDIM update
(see the paper, Section 2.7); `standard` is DDIM with eta = 0. Optional post-processing: `scripts/postprocess_dc.py`.
Use `--dx` for the true trace spacing (12.5 m assumed); `dt` is read from the SEGY header.
Summaries are written to `summary_PSNR.md`, `summary_SSIM.md` and `per_sample.csv` in the output folder.

## Limits
* One synthetic survey (BP 2004), simulated noise; no field data. The f-k baseline is tuned to the simulated noise.
* The ground-roll model is an idealised dispersive wave-train, not a field recording.
* The test set of the final protocol has 120 patches (6 per scenario, 20 scenarios).
