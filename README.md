# SwinPix: Two-Stage Swin-UNet & PatchGAN for Low-Dose Brain PET Denoising

**SwinPix** is a two-stage PyTorch framework for restoring diagnostic-quality brain PET images from ultra-low-dose (5% count, Dose Reduction Factor = 20) acquisitions. Stage 1 (Phase 2) pretrains a Hybrid **Swin-UNet** generator using ICNR-initialized PixelShuffle upsampling and a composite Charbonnier + SSIM + 2D FFT frequency-domain loss to suppress Poisson noise without checkerboard artifacts. Stage 2 (Phase 3) refines anatomical sharpness and high-frequency tissue texture by fine-tuning the generator inside a conditional **Spectral-Normalized PatchGAN** framework with VGG19 perceptual loss and LSGAN adversarial supervision.

![Qualitative Reconstruction Comparison](assets/qualitative_comparison.png)

---

## Repository Structure

```text
.
├── assets/                          # Figures and metric comparison plots for documentation
├── configs/                         # YAML experiment and preprocessing configurations
│   ├── phase1_preprocessing.yaml    # Phase 1 DICOM-to-slice preprocessing parameters
│   ├── phase2_swin_unet.yaml        # Phase 2 Swin-UNet pretraining hyperparameters
│   └── phase3_gan.yaml              # Phase 3 conditional PatchGAN fine-tuning config
├── docs/                            # Technical specifications, statistical reports, CSV logs
├── notebooks/                       # Exploration, preprocessing QC, and evaluation notebooks
├── scripts/                         # Executable CLI entry points
│   ├── preprocess.py                # Phase 1 preprocessing pipeline runner
│   ├── train.py                     # Phase 2 Swin-UNet training
│   ├── train_gan.py                 # Phase 3 conditional PatchGAN refinement
│   ├── evaluate.py                  # Standard test-set evaluation (PSNR, SSIM, RMSE, MAE)
│   ├── infer.py                     # Single-slice / NIfTI denoising inference
│   ├── edge_aware_eval.py           # Post-hoc Sobel edge-preservation metrics (EW-MAE, GM-MAE)
│   ├── benchmark.py                 # Parameter count, FLOPs, inference latency & VRAM benchmark
│   ├── run_statistics.py            # Paired statistical comparison (Phase 2 vs Phase 3)
│   └── make_comparison_figure.py    # 4-column qualitative comparison grid generator
├── src/                             # Core modular PyTorch & preprocessing package
│   ├── analysis/                    # Evaluators and classical/CNN baseline comparisons
│   ├── data/                        # NIfTI slice PETDataset & DataLoader factory
│   ├── losses/                      # Charbonnier, Hybrid (L1/Charb + SSIM + FFT), VGG19 Perceptual
│   ├── metrics/                     # PSNR, SSIM, EW-MAE, and GM-MAE metrics
│   ├── models/                      # SwinUNet (PixelShuffle + ICNR) & PatchGANDiscriminator
│   ├── preprocessing/               # Stage 01-09 DICOM/MNI152/Poisson-noise/split modules
│   ├── training/                    # PETTrainer (Phase 2) & GANTrainer (Phase 3)
│   └── utils/                       # Logging, NIfTI/file helpers, JSON & visualization utils
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Installation & Environment Setup

Python **3.10+** and a CUDA-enabled PyTorch installation are recommended.

```bash
# 1. Clone the repository
git clone https://github.com/AmirrezaHakam/name.git
cd name

# 2. Create and activate a virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# 3. Install PyTorch (adjust CUDA wheel index as needed: https://pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 4. Install remaining dependencies
pip install -r requirements.txt
```

---

## Data Preparation

The deep learning pipeline expects subject-wise CSV split files (no patient leakage across splits) pointing to paired low-dose (`noisy_path` or `input_path`) and full-dose (`clean_path` or `target_path`) 3D/2D NIfTI volumes (`.nii` / `.nii.gz`):

```text
data/
├── raw/
│   ├── metadata.csv
│   └── <subject_id>/.../*.dcm
└── processed/
    ├── stage05_intensity_normalized/
    │   └── <subject_id>_norm.nii.gz
    ├── stage06_simulated_noise/
    │   └── DRF20/<subject_id>_drf20.nii.gz
    └── stage07_dataset_splits/
        ├── train_split.csv          # columns: subject_id, noisy_path, clean_path
        ├── val_split.csv
        └── test_split.csv
```

To run Phase 1 preprocessing from raw DICOM volumes:

```bash
python scripts/preprocess.py --config configs/phase1_preprocessing.yaml
```

---

## Usage: Training, Evaluation & Inference

### 1. Phase 2 — Supervised Swin-UNet Pretraining

```bash
python scripts/train.py --config configs/phase2_swin_unet.yaml
```

Checkpoints are saved under `experiments/exp001_baseline_swin_unet/checkpoints/` (`best.pth`, `latest.pth`).

### 2. Phase 3 — Conditional PatchGAN Refinement

```bash
python scripts/train_gan.py --config configs/phase3_gan.yaml
```

Checkpoints are saved under `experiments/exp002_gan_refinement/checkpoints/` (`best_gan.pth`, `latest_gan.pth`).

### 3. Quantitative & Edge-Aware Evaluation

```bash
# Standard evaluation (PSNR, SSIM, RMSE, MAE + best/worst visualizations)
python scripts/evaluate.py \
    --checkpoint experiments/exp002_gan_refinement/checkpoints/best_gan.pth \
    --test_csv data/processed/stage07_dataset_splits/test_split.csv \
    --output_dir evaluation_results \
    --config configs/phase3_gan.yaml

# Post-hoc Sobel edge-preservation evaluation (EW-MAE, GM-MAE)
python scripts/edge_aware_eval.py \
    --test_csv data/processed/stage07_dataset_splits/test_split.csv \
    --phase both

# Hardware, parameter count, FLOPs, and latency benchmark
python scripts/benchmark.py
```

### 4. Single-Volume / Slice Inference

```bash
python scripts/infer.py \
    --input path/to/low_dose_pet.nii.gz \
    --output outputs/denoised_slice.png \
    --checkpoint experiments/exp002_gan_refinement/checkpoints/best_gan.pth \
    --config configs/phase3_gan.yaml
```

---

## Quantitative Summary

Evaluated on the held-out ADNI brain PET test set (DRF = 20, 5% dose):

| Stage | Model | PSNR (dB) ↑ | SSIM ↑ | RMSE ↓ | MAE ↓ |
|---|---|---|---|---|---|
| Phase 2 ($n=126$) | Hybrid Swin-UNet | $22.78 \pm 2.80$ | $0.8571 \pm 0.0286$ | $0.0744 \pm 0.0094$ | $0.0433 \pm 0.0061$ |
| Phase 3 ($n=125$, brain-only) | SwinPix (Swin-UNet + PatchGAN) | **$30.63 \pm 2.04$** | **$0.9406 \pm 0.0254$** | **$0.0303 \pm 0.0087$** | **$0.0192 \pm 0.0065$** |

![Metrics Distribution Comparison](assets/combined_metrics_comparison.png)

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@mastersthesis{hakam2026swinpix,
  author  = {Amirreza Hakam},
  title   = {SwinPix: Hybrid Swin-UNet and Conditional PatchGAN for Low-Dose Brain PET Image Denoising},
  year    = {2026},
  note    = {Master's Thesis}
}
```

## License

This project is released under the [MIT License](LICENSE).
