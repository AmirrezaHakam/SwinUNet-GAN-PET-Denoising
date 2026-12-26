# Contributing to SwinPix

Thank you for your interest in contributing to **SwinUNet-GAN-PET-Denoising**.

## Prerequisites

- Python 3.10+
- Virtual environment with dependencies installed (`pip install -r requirements.txt`)

## Workflow

1. Fork the repository and create a branch from `main` (e.g. `feat/your-change` or `fix/your-bug`).
2. Follow the Ruff formatting/lint settings defined in `pyproject.toml` (`line-length = 100`, `target-version = "py311"`):
   ```bash
   ruff check src scripts
   ```
3. Never commit raw medical imaging datasets (`.nii`, `.nii.gz`, `.dcm`), patient metadata, or large PyTorch checkpoints (`.pt`, `.pth`).
4. Keep diffs focused with LF line endings.

## Pull Requests

- Fill out the pull request template and note which configuration YAML (`configs/*.yaml`) and scripts were exercised.
