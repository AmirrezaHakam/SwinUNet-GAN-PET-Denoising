# Chapter 4 Complete Evidence Report

**Generated:** 2026-08-19
**Scope:** Complete workspace inspection of `D:\Books\Master\Thesis\Codes` for PET image denoising thesis, Chapter 4 ("Results and Simulations"), method "SwinPix" (Swin-UNet generator + conditional PatchGAN discriminator, two-stage training: Phase 2 generator pretraining, Phase 3 GAN refinement).

**Labeling convention used throughout this document:**
- `VERIFIED_FROM_CODE` — confirmed by reading source `.py`/`.yaml` files directly
- `VERIFIED_FROM_RESULT_FILE` — confirmed by reading a CSV/log/report file directly
- `CALCULATED_FROM_AVAILABLE_DATA` — computed in this session from raw data (Python/statistics), not pre-existing in any file
- `INFERRED_WITH_LIMITATION` — stated in workspace documentation but not independently verifiable, or an assumption made by the original authors
- `NOT_FOUND_IN_WORKSPACE` — searched for and confirmed absent

---

## 1. Executive Summary

This report documents an exhaustive, evidence-based inspection of the SwinPix PET denoising codebase to support Chapter 4 of the thesis. Key findings:

- The project implements a two-phase pipeline: **Phase 2** (Swin-UNet generator pretraining with Charbonnier+SSIM+Frequency loss) and **Phase 3** (GAN refinement adding VGG perceptual + LSGAN adversarial loss, initialized from the Phase 2 checkpoint). `VERIFIED_FROM_CODE`
- Test set: **126 slices from 19 unique subjects**, subject-wise split via `GroupShuffleSplit` (80/10/10), seed=42. `VERIFIED_FROM_CODE` + `CALCULATED_FROM_AVAILABLE_DATA`
- Phase 2 test performance: **PSNR 22.7798 ± 2.7973 dB, SSIM 0.8571 ± 0.0286, RMSE 0.074367 ± 0.009384, MAE 0.043290 ± 0.006128** (n=126). `VERIFIED_FROM_RESULT_FILE`
- Phase 3 test performance (brain-only, authoritative file): **PSNR 30.6288 ± 2.0421 dB, SSIM 0.9406 ± 0.0254, RMSE 0.030317 ± 0.008714, MAE 0.019215 ± 0.006466** (n=125). `VERIFIED_FROM_RESULT_FILE`
- All four metric improvements (Phase 3 vs Phase 2) are statistically significant (p < 10⁻⁴⁷) with very large effect sizes (Cohen's d > 2.8). `VERIFIED_FROM_RESULT_FILE`
- **Critical data-integrity finding:** four different Phase-3-related result CSVs exist with materially different PSNR distributions (22.78, 30.83, 30.63 brain-only, 33.54, 17.16 dB across various files); provenance of two of them could not be resolved. `CALCULATED_FROM_AVAILABLE_DATA` + `INFERRED_WITH_LIMITATION`
- **No true ablation experiments exist** for either the Swin Transformer mechanism or isolated loss-term combinations. A non-Swin CNN baseline (`VanillaUNet`) exists in code but is unexecutable (imports a nonexistent class `SwinTransformerSys`) and has no output files. `VERIFIED_FROM_CODE` + `NOT_FOUND_IN_WORKSPACE`
- A genuine post-hoc Sobel-gradient edge-preservation analysis was performed in this investigation directly on real model inference (not synthetic data). `CALCULATED_FROM_AVAILABLE_DATA`
- Several qualitative figures (`fig_4_5_2_9panel_*.png`) are explicitly documented as using **synthetic image arrays**, not real reconstructions. `VERIFIED_FROM_RESULT_FILE`
- Hardware/software specifications reflect the **current inspection session's environment only**; no training-time environment snapshot exists in the workspace. `INFERRED_WITH_LIMITATION`

---

## 2. Project and Experiment Overview

### 2.1 Final Checkpoints Identified

| Checkpoint | Path | Size (bytes) | Label |
|---|---|---|---|
| Phase 2 best | `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/checkpoints/best.pth` | 413,991,229 | `VERIFIED_FROM_CODE` |
| Phase 2 best (duplicate) | `Phase3_DeepLearning/experiments/exp001_baseline_swin_unet/checkpoints/best.pth` | 413,991,229 | `VERIFIED_FROM_CODE` |
| Phase 2 latest | `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/checkpoints/latest.pth` | 414,038,893 | `VERIFIED_FROM_CODE` |
| Phase 3 best (GAN) | `Phase3_DeepLearning/experiments/exp002_gan_refinement/checkpoints/best_gan.pth` | 447,291,869 | `VERIFIED_FROM_CODE` |
| Phase 3 latest (GAN) | `Phase3_DeepLearning/experiments/exp002_gan_refinement/checkpoints/latest_gan.pth` | 447,294,253 | `VERIFIED_FROM_CODE` |

Both `best.pth` copies are byte-identical in size (same file, duplicated across Phase2/Phase3 folders).

### 2.2 Scope of Evaluation

The workspace contains **a direct comparison between Phase 2 and Phase 3** models, both evaluated on the same 126-slice test set. `VERIFIED_FROM_RESULT_FILE`

### 2.3 Input and Target Image Definitions

| Item | Value | Source | Label |
|---|---|---|---|
| Low-count PET input | NIfTI files at `Data/Processed/stage06_simulated_noise/DRF20/*.nii.gz`, column `noisy_path`/`input_path` | `Phase2_DeepLearning/src/data/dataset.py:75-84`; `Data/Processed/stage07_dataset_splits/test_split.csv` column `noisy_path` | `VERIFIED_FROM_CODE` |
| Full-count/reference PET target | NIfTI files at `Data/Processed/stage05_intensity_normalized/*.nii.gz`, column `clean_path`/`target_path` | `dataset.py:75-84`; `test_split.csv` column `clean_path` | `VERIFIED_FROM_CODE` |
| Image dimensionality | **2D only** — center axial slice extracted from each 3D volume (`center_slice = data.shape[2] // 2`) | `dataset.py:115-141` | `VERIFIED_FROM_CODE` |
| Image size/resolution | 256 × 256, resized via bilinear interpolation with antialiasing | `dataset.py:180-204`; `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml:17,35` | `VERIFIED_FROM_CODE` |
| Normalization/scaling range | Min-max normalized to **[0, 1]** after 1st–99th percentile clipping | `dataset.py:143-164` | `VERIFIED_FROM_CODE` |
| Slices vs. volumes | 2D slices processed (not 3D volumes) | `dataset.py:115-141` | `VERIFIED_FROM_CODE` |

### 2.4 Train/Validation/Test Split Methodology

| Item | Value | Source | Label |
|---|---|---|---|
| Splitting method | `sklearn.model_selection.GroupShuffleSplit`, grouped by `subject_id` | `Phase1_Preprocessing/modules/stage07_data_splitting.py:22,36` | `VERIFIED_FROM_CODE` |
| Split ratios | 80% train / 10% val / 10% test | `stage07_data_splitting.py:44-46` | `VERIFIED_FROM_CODE` |
| Random seed | 42 | `stage07_data_splitting.py:47` | `VERIFIED_FROM_CODE` |
| Test-set subjects | **19 unique subjects** | calculated from `Data/Processed/stage07_dataset_splits/test_split.csv`, column `subject_id` | `CALCULATED_FROM_AVAILABLE_DATA` |
| Test-set rows/slices | **126 rows** | same file | `CALCULATED_FROM_AVAILABLE_DATA` |
| Subject-wise split confirmed | Yes — `GroupShuffleSplit` grouping by `subject_id` guarantees no subject appears in more than one split, preventing data leakage at the subject level | `stage07_data_splitting.py:22,34-80` | `VERIFIED_FROM_CODE` |
| Train/val exact row counts | **Not found** — `train_csv`/`val_csv` referenced by config but not opened/counted in this inspection | `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml:13-14` | `NOT_FOUND_IN_WORKSPACE` |

### 2.5 Dataset Identity, Acquisition, Dose Protocol

| Item | Value | Source | Label |
|---|---|---|---|
| Dataset name | ADNI (Alzheimer's Disease Neuroimaging Initiative), "ADNI (FDG-PET / Pre-processed / Averaged)" | `Phase0_Exploration/00_dataset_exploration.ipynb` lines 26-30 | `INFERRED_WITH_LIMITATION` (stated only in exploratory notebook, not in Phase1-3 pipeline code) |
| Manifest file referenced | `NEW-DATA_12_17_2025 (1).csv` | `00_dataset_exploration.ipynb` lines 94-98 | `INFERRED_WITH_LIMITATION` — file itself **not found anywhere in workspace** |
| Cohorts | Cognitively Normal (CN) and Mild Cognitive Impairment (MCI) | `00_dataset_exploration.ipynb` lines 94-98 | `VERIFIED_FROM_CODE` (as stated in notebook) |
| Dataset composition claim (Phase 0 exploratory) | "1119 PET scans from 300 subjects" | `00_dataset_exploration.ipynb` lines 818-822 | `INFERRED_WITH_LIMITATION` — Phase 0 exploratory figure, not reconciled with final 19-subject test split |
| Subject folders found (exploration) | 188 subject folders at `D:\Books\Master\Thesis\Data\Dataset\ADNI` | `00_dataset_exploration.ipynb` lines 583-587 | `INFERRED_WITH_LIMITATION` |
| Tracer | Assumed/defaulted to FDG when not explicitly stated; notebook's own output: `Tracer: Other/FDG-Implicit    1118` | `00_dataset_exploration.ipynb` lines 402-406, 769-777 | `INFERRED_WITH_LIMITATION` — **explicitly an assumption in the source notebook itself, not a confirmed metadata field** |
| Scanner/manufacturer | Not extracted anywhere in code | — | `NOT_FOUND_IN_WORKSPACE` |
| Dose-reduction protocol | **Simulated** Poisson noise, DRF ∈ {2, 10, 20}; actual train/val/test pipeline uses **DRF=20** (5% simulated dose) | `Phase1_Preprocessing/modules/stage06_noise_simulation.py:42-172,62-63,100`; confirmed via `noisy_path` column pointing to `stage06_simulated_noise/DRF20/` in `test_split.csv` | `VERIFIED_FROM_CODE` |
| Preprocessing pipeline stages | stage01 DICOM→NIfTI, stage02 resampling, stage03 spatial normalization, stage04 skull stripping, stage05 intensity normalization, stage06 noise simulation, stage07 data splitting, stage08 slice extraction, stage09 dataloader | file names in `Phase1_Preprocessing/modules/` | `VERIFIED_FROM_CODE` |

### 2.6 Poisson Noise Simulation Formula (DRF)

```
1. C_full_dose  = I_clean × SCALE_FACTOR                (SCALE_FACTOR = 1000.0)
2. C_low_dose   = C_full_dose / DRF
3. C_noisy      ~ Poisson(C_low_dose)   [applied only to non-zero/brain voxels via mask]
4. I_noisy      = clip( (C_noisy × DRF) / SCALE_FACTOR, 0, 1 )
```
Source: `Phase1_Preprocessing/modules/stage06_noise_simulation.py:121-172`. `VERIFIED_FROM_CODE`
Random seed for noise generation: 42 (`stage06_noise_simulation.py:64,84`). `VERIFIED_FROM_CODE`

---

## 3. Dataset and Data Splits

### 3.1 Dataset Description Table

| Item | Value | Source | Label |
|---|---|---|---|
| Source dataset name | ADNI (FDG-PET, pre-processed/averaged) | `00_dataset_exploration.ipynb` L26-30 | `INFERRED_WITH_LIMITATION` |
| Data root (exploration stage) | `D:\Books\Master\Thesis\Data\Dataset\ADNI` | `00_dataset_exploration.ipynb` L491-495, L602-606 | `INFERRED_WITH_LIMITATION` |
| Number of subjects (exploration claim) | 300 | `00_dataset_exploration.ipynb` L818-822 | `INFERRED_WITH_LIMITATION` |
| Number of scans (exploration claim) | 1119 | same | `INFERRED_WITH_LIMITATION` |
| Test-set subjects (verified) | **19** | calculated from `test_split.csv` column `subject_id` | `CALCULATED_FROM_AVAILABLE_DATA` |
| Test-set slices (verified) | **126** | calculated from `test_split.csv` row count | `CALCULATED_FROM_AVAILABLE_DATA` |
| Average slices per subject (Phase 2 test set) | 6.6 | `thesis_analysis_outputs/statistical_report.txt` line 17 | `VERIFIED_FROM_RESULT_FILE` |
| Train/val split row counts | Not found | — | `NOT_FOUND_IN_WORKSPACE` |
| Input image definition | Low-dose PET, DRF=20 | `test_split.csv` column `noisy_path` | `VERIFIED_FROM_RESULT_FILE` |
| Reference image definition | Full-dose PET | `test_split.csv` column `clean_path` | `VERIFIED_FROM_RESULT_FILE` |
| Exclusion criteria | None found beyond file-existence checks | `dataset.py:97-111` (`_verify_paths`) | `NOT_FOUND_IN_WORKSPACE` |
| Data-quality checks | Only path-existence verification | `dataset.py:97-111` | `VERIFIED_FROM_CODE` (limited scope) |
| Background-slice flag | One test slice (idx 73, subject `057_S_1007`) flagged `is_background=True`; Phase 2 PSNR for this slice = 52.6987... dB | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv` row 74 (slice_idx=73) | `VERIFIED_FROM_RESULT_FILE` |

### 3.2 Test Split CSV Schema (verified directly)

`Data/Processed/stage07_dataset_splits/test_split.csv` columns: `subject_id, clean_path, noisy_path, clean_filename, noisy_filename, split`. `VERIFIED_FROM_RESULT_FILE`

Example row 1: `subject_id=002_S_4799`, `clean_path=D:\Books\Master\Thesis\Data\Processed\stage05_intensity_normalized\002_S_4799_2012-07-13_normalized_intensity_normalized.nii.gz`, `noisy_path=D:\Books\Master\Thesis\Data\Processed\stage06_simulated_noise\DRF20\002_S_4799_2012-07-13_normalized_normalized_DRF20.nii.gz`, `split=test`. `VERIFIED_FROM_RESULT_FILE`

All 126 `clean_path` and `noisy_path` files were confirmed to exist on disk during this inspection (0 missing). `CALCULATED_FROM_AVAILABLE_DATA`

### 3.3 Data Leakage Prevention Evidence

`GroupShuffleSplit` groups by `subject_id` before splitting (`stage07_data_splitting.py:22,36`), which structurally prevents any subject's slices from appearing in more than one of train/val/test. `VERIFIED_FROM_CODE`. No independent cross-check (e.g., a script verifying zero subject-ID overlap between the three split CSVs) was found in the workspace; this is a property of the splitting method, not separately verified for the actual output CSVs. `INFERRED_WITH_LIMITATION`

---

## 4. Preprocessing and Normalization

### 4.1 Normalization

| Item | Value | Source | Label |
|---|---|---|---|
| Method | `minmax` with 1st–99th percentile clipping, rescaled to [0,1] | `dataset.py:143-164` | `VERIFIED_FROM_CODE` |
| Alternative method (unused) | `zscore` (mean/std, clip [-3,3], rescale to [0,1]) — implemented but not used in any active config | `dataset.py:166-178` | `VERIFIED_FROM_CODE` |
| Percentile range used | (1.0, 99.0) | `train.py:139-140`; `gan_trainer.py:127-128` | `VERIFIED_FROM_CODE` |

### 4.2 Resizing

Bilinear interpolation with antialiasing to 256×256 via `torchvision.transforms.functional.resize`. Source: `dataset.py:180-204`. `VERIFIED_FROM_CODE`

### 4.3 Augmentation (training split only)

| Step | Detail | Source | Label |
|---|---|---|---|
| Horizontal flip | `TF.hflip`, probability = `flip_prob` (config `random_flip`) | `dataset.py:220-223` | `VERIFIED_FROM_CODE` |
| Vertical flip | `TF.vflip`, **independently** rolled at same `flip_prob` | `dataset.py:225-228` | `VERIFIED_FROM_CODE` |
| Rotation | Fixed 50% chance (hardcoded), then continuous random angle in [−max_rotation, +max_rotation] | `dataset.py:230-247` | `VERIFIED_FROM_CODE` |
| Config values (Phase 2) | `enabled: true`, `random_flip: 0.5`, `random_rotation: 90` | `exp001_baseline_swin_unet.yaml:26-29` | `VERIFIED_FROM_CODE` |
| Augmentation gating | Enabled only if `mode == "train"` | `dataset.py:58-60` | `VERIFIED_FROM_CODE` |
| Input/target consistency | Same random transform applied identically to input and target | `dataset.py:206-248` | `VERIFIED_FROM_CODE` |

### 4.4 Preprocessing Pipeline Stages (Phase 1)

| Stage | File | Label |
|---|---|---|
| stage01 DICOM→NIfTI conversion | `Phase1_Preprocessing/modules/stage01_dicom_converter.py` | `VERIFIED_FROM_CODE` |
| stage02 resampling | `Phase1_Preprocessing/modules/stage02_resampling.py` | `VERIFIED_FROM_CODE` |
| stage03 spatial normalization | `Phase1_Preprocessing/modules/stage03_spatial_normalization.py` | `VERIFIED_FROM_CODE` |
| stage04 skull stripping | `Phase1_Preprocessing/modules/stage04_skull_stripping.py` | `VERIFIED_FROM_CODE` |
| stage05 intensity normalization | `Phase1_Preprocessing/modules/stage05_intensity_normalization.py` (normalizes to [0,1] while preserving background=0) | `VERIFIED_FROM_CODE` |
| stage06 noise simulation | `Phase1_Preprocessing/modules/stage06_noise_simulation.py` | `VERIFIED_FROM_CODE` |
| stage07 data splitting | `Phase1_Preprocessing/modules/stage07_data_splitting.py` | `VERIFIED_FROM_CODE` |
| stage08 slice extraction | `Phase1_Preprocessing/modules/stage08_slice_extraction.py` | `VERIFIED_FROM_CODE` (file exists; contents not read in depth) |
| stage09 dataloader | `Phase1_Preprocessing/modules/stage09_dataloader.py` | `VERIFIED_FROM_CODE` (file exists; contents not read in depth) |

---

## 5. Hardware and Software Environment

**Important limitation:** all values below were captured from the **current inspection session's environment**, not from any training-time log. No `requirements.txt`, `environment.yml`, or environment snapshot exists anywhere in the workspace. `INFERRED_WITH_LIMITATION` applies to the entire section as a caveat.

| Item | Value | Source | Label |
|---|---|---|---|
| Python version | 3.11.9 | `python --version` (this session) | `CALCULATED_FROM_AVAILABLE_DATA` |
| PyTorch version | 2.9.1+cu128 | `torch.__version__` | `CALCULATED_FROM_AVAILABLE_DATA` |
| torchvision version | 0.24.1+cu128 | `torchvision.__version__` | `CALCULATED_FROM_AVAILABLE_DATA` |
| CUDA version | 12.8 | `torch.version.cuda` | `CALCULATED_FROM_AVAILABLE_DATA` |
| cuDNN version | 91002 | `torch.backends.cudnn.version()` | `CALCULATED_FROM_AVAILABLE_DATA` |
| GPU model | NVIDIA GeForce RTX 4060 Laptop GPU | `torch.cuda.get_device_name(0)` | `CALCULATED_FROM_AVAILABLE_DATA` |
| GPU memory | 8.585216 GB | `torch.cuda.get_device_properties(0).total_memory` | `CALCULATED_FROM_AVAILABLE_DATA` |
| Operating System | Not explicitly queried (Windows inferred from `D:\...` paths) | — | `NOT_FOUND_IN_WORKSPACE` |
| CPU model | Not found | — | `NOT_FOUND_IN_WORKSPACE` |
| RAM | Not found | — | `NOT_FOUND_IN_WORKSPACE` |
| IDE/environment file | No `.vscode`, `requirements.txt`, or `environment.yml` found in project | — | `NOT_FOUND_IN_WORKSPACE` |
| Training-time environment confirmation | Cannot be confirmed to match current session | — | `NOT_FOUND_IN_WORKSPACE` |

---

## 6. Phase 2 Training Configuration

Source config: `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml`. Source training script: `Phase2_DeepLearning/src/training/train.py`. All entries `VERIFIED_FROM_CODE` unless noted.

### 6.1 Experiment / Data Configuration

| Parameter | Value | Source line(s) |
|---|---|---|
| Experiment name | `exp001_baseline_swin_unet` | `exp001_baseline_swin_unet.yaml:5` |
| Seed | 42 | `exp001_baseline_swin_unet.yaml:7` |
| Image size | 256 | `exp001_baseline_swin_unet.yaml:17,35` |
| In/out channels | 1 / 1 | `exp001_baseline_swin_unet.yaml:18-19,37-38` |
| Batch size | 24 | `exp001_baseline_swin_unet.yaml:21` |
| Num workers | 4 | `exp001_baseline_swin_unet.yaml:22` |
| pin_memory / persistent_workers | true / true | `exp001_baseline_swin_unet.yaml:23-24` |
| Augmentation | enabled=true, random_flip=0.5, random_rotation=90 | `exp001_baseline_swin_unet.yaml:26-29` |

### 6.2 Model Configuration (Swin-UNet Generator)

| Parameter | Value | Source line(s) |
|---|---|---|
| patch_size | 4 | `exp001_baseline_swin_unet.yaml:36` |
| embed_dim | 96 | `exp001_baseline_swin_unet.yaml:39` |
| depths (encoder) | [2, 2, 6, 2] | `exp001_baseline_swin_unet.yaml:40` |
| decoder_depths | [2, 2, 2] | `exp001_baseline_swin_unet.yaml:41` |
| num_heads | [3, 6, 12, 24] | `exp001_baseline_swin_unet.yaml:42` |
| window_size | 8 | `exp001_baseline_swin_unet.yaml:43` |
| mlp_ratio | 4.0 | `exp001_baseline_swin_unet.yaml:44` |
| dropout / attn_dropout | 0.0 / 0.0 | `exp001_baseline_swin_unet.yaml:45-46` |
| Total parameters | **34,425,589** (measured via `sum(p.numel() for p in model.parameters())`) | measured in prior session via `train.py:198` equivalent call | `CALCULATED_FROM_AVAILABLE_DATA` |

### 6.3 Training Hyperparameters

| Parameter | Value | Source line(s) |
|---|---|---|
| Optimizer | AdamW | `train.py:217` |
| Learning rate | 1e-4 (0.0001) | `exp001_baseline_swin_unet.yaml:55` |
| Weight decay | 0.01 | `exp001_baseline_swin_unet.yaml:56` |
| Betas | [0.9, 0.999] | `exp001_baseline_swin_unet.yaml:57` |
| Scheduler | CosineAnnealingWarmRestarts | `train.py:224-229` |
| T_0 | 10 | `exp001_baseline_swin_unet.yaml:60` |
| T_mult | 2 | `exp001_baseline_swin_unet.yaml:61` |
| eta_min | 1e-6 (0.000001) | `exp001_baseline_swin_unet.yaml:62` |
| Epochs (configured max) | 100 | `exp001_baseline_swin_unet.yaml:52` |
| Gradient clipping | `clip_grad_norm_(max_norm=1.0)` | `train.py:365` |
| Checkpoint selection criterion | Lowest `val_loss` | `train.py:534-536` |
| Early stopping | **Not found** — training runs full configured epochs | absence confirmed in `train.py` | `NOT_FOUND_IN_WORKSPACE` |
| Mixed precision (AMP) | **Not found** — no `torch.cuda.amp`/`autocast`/`GradScaler` | grep across all `.py` files, zero matches | `NOT_FOUND_IN_WORKSPACE` |

### 6.4 Loss Function (Phase 2) — HybridLoss

Formula (source: `Phase2_DeepLearning/src/training/losses.py:11-138`; base loss from `charbonnier_loss.py`):

```
L_stage1 = λ_base · L_Charbonnier + λ_ssim · L_SSIM + λ_freq · L_freq

L_Charbonnier(x) = mean( sqrt( (pred-target)^2 + ε^2 ) ),  ε = 1e-3
L_SSIM           = 1 - SSIM(pred, target)   [11x11 avg-pool window approximation, not Gaussian]
L_freq           = L1( |FFT2(pred)|, |FFT2(target)| )   [magnitude spectrum]
```

Weights (`exp001_baseline_swin_unet.yaml:64-67`):
```yaml
loss:
  l1_weight: 1.0     # λ_base — applied to CharbonnierLoss (naming inconsistency: not plain L1)
  ssim_weight: 1.0   # λ_ssim
  freq_weight: 0.1   # λ_freq
```
Charbonnier epsilon = 1e-3, set at `train.py:246`.

**Note on naming:** the YAML key `l1_weight` scales a `CharbonnierLoss` instance, not `nn.L1Loss` — confirmed at `train.py:246-254`. `VERIFIED_FROM_CODE`

### 6.5 Best Epoch Achieved

Calculated from `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/logs/training_log.csv`: **best epoch = 72 / 100** (criterion: lowest `val_loss`). `CALCULATED_FROM_AVAILABLE_DATA`

Training log columns: `epoch, train_loss, train_l1, train_ssim, train_freq, val_loss, val_psnr, val_ssim, learning_rate, time_elapsed`. `VERIFIED_FROM_RESULT_FILE`

Sample rows (epoch 1-9) directly read from file:
```
epoch,train_loss,train_l1,train_ssim,train_freq,val_loss,val_psnr,val_ssim,learning_rate,time_elapsed
1,1.3562951223416762,0.255907151509415,0.6097599064761942,4.906280517578125,1.076707649230957,10.036546516418458,0.3105915427207947,9.757729755661011e-05,349.545185
2,1.13968264921145,0.23063976453109222,0.4992220848798752,4.098207901824605,1.1325810909271241,9.758685684204101,0.27346298694610593,9.05463412215599e-05,347.602489
9,0.9642808708277616,0.14703432978554207,0.3907858038490469,4.264607266946272,0.5080390334129333,19.904211807250977,0.9542234539985657,3.4227024433899e-06,347.555086
```
`VERIFIED_FROM_RESULT_FILE`

### 6.6 Second Phase-2 Experiment Folder (Empty)

`Phase2_DeepLearning/experiments/exp002_full_run_swin_unet/logs/training_log.csv` exists as a file but contains **0 data rows** (confirmed via `csv.DictReader` — empty list). This run was started (checkpoints folder exists) but never produced any logged epochs. `VERIFIED_FROM_RESULT_FILE`

---

## 7. Phase 3 Training Configuration

Source config: `Phase3_DeepLearning/config/config_gan.yaml`. Source training script: `Phase3_DeepLearning/src/training/gan_trainer.py`. All entries `VERIFIED_FROM_CODE` unless noted.

### 7.1 Experiment / Data Configuration

| Parameter | Value | Source line(s) |
|---|---|---|
| Experiment name | `exp002_gan_refinement` | `config_gan.yaml:5` |
| Seed | 42 | `config_gan.yaml:7` |
| Phase 2 checkpoint path | `D:/Books/Master/Thesis/Codes/Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/checkpoints/best.pth` | `config_gan.yaml:9` |
| Image size | 256 | `config_gan.yaml:20,35` |
| Batch size | 12 (reduced vs. Phase 2 due to GAN memory usage) | `config_gan.yaml:25` |
| Num workers | 4 | `config_gan.yaml:26` |

### 7.2 Generator Configuration (must match Phase 2 exactly)

| Parameter | Value | Source line(s) |
|---|---|---|
| img_size | 256 | `config_gan.yaml:35` |
| patch_size | 4 | `config_gan.yaml:36` |
| embed_dim | 96 | `config_gan.yaml:39` |
| depths | [2, 2, 6, 2] | `config_gan.yaml:40` |
| decoder_depths | [2, 2, 2] | `config_gan.yaml:41` |
| num_heads | [3, 6, 12, 24] | `config_gan.yaml:42` |
| window_size | 8 | `config_gan.yaml:43` |
| mlp_ratio | 4.0 | `config_gan.yaml:44` |
| qkv_bias | true | `config_gan.yaml:45` |
| drop_rate / attn_drop_rate | 0.0 / 0.0 | `config_gan.yaml:46-47` |

### 7.3 Discriminator Configuration (Conditional PatchGAN)

| Parameter | Value | Source line(s) |
|---|---|---|
| in_channels | 2 (concatenated low-dose + target/fake) | `config_gan.yaml:51` |
| base_channels | 64 | `config_gan.yaml:52` |
| n_layers | 3 | `config_gan.yaml:53` (comment: "Standard for 70x70 PatchGAN") |
| norm_type | spectral | `config_gan.yaml:54` |
| Measured output shape | (B, 1, 30, 30) | measured by instantiating `PatchGANDiscriminator(in_channels=2, base_channels=64, num_layers=3, use_spectral_norm=True)` | `CALCULATED_FROM_AVAILABLE_DATA` |
| Measured receptive field | 70×70 (derived from stride/kernel arithmetic) | derived | `CALCULATED_FROM_AVAILABLE_DATA` |
| Measured total discriminator parameters | 2,763,713 | measured via `sum(p.numel() for p in discriminator.parameters())` | `CALCULATED_FROM_AVAILABLE_DATA` |

### 7.4 Training Hyperparameters

| Parameter | Value | Source line(s) |
|---|---|---|
| Epochs (configured max) | 50 | `config_gan.yaml:60` |
| Generator optimizer | Adam | `gan_trainer.py:248-252` |
| Generator LR | 2e-5 (0.00002) | `config_gan.yaml:64` |
| Generator betas | [0.5, 0.999] | `config_gan.yaml:65` |
| Generator weight_decay (configured) | 0.0001 | `config_gan.yaml:66` |
| Generator weight_decay (actually applied) | **0 (default) — configured value is never read/passed to `Adam()`** | `gan_trainer.py:248-258` (confirmed absence of `weight_decay` kwarg usage) | `VERIFIED_FROM_CODE` (discrepancy) |
| Discriminator optimizer | Adam | `gan_trainer.py:254-258` |
| Discriminator LR | 2e-5 (0.00002) | `config_gan.yaml:70` |
| Discriminator betas | [0.5, 0.999] | `config_gan.yaml:71` |
| Discriminator weight_decay (configured, not applied) | 0.0001 | `config_gan.yaml:72` |
| LR scheduler | **Not found** — no scheduler instantiated anywhere in `gan_trainer.py` | absence confirmed | `NOT_FOUND_IN_WORKSPACE` |
| Gradient clipping (generator only) | `clip_grad_norm_(max_norm=1.0)` | `gan_trainer.py:390` |
| Checkpoint selection criterion | Highest `val_psnr` | `gan_trainer.py:551-553` |
| Save/log interval | save_interval=5, log_interval=10 | `config_gan.yaml:80-81` |
| Pretrained generator | Yes — loaded from Phase 2 `best.pth`, `strict=True` with fallback to `strict=False` | `gan_trainer.py:181-205`; `config_gan.yaml:83-84` |
| Early stopping | **Not found** | absence confirmed | `NOT_FOUND_IN_WORKSPACE` |
| Mixed precision (AMP) | **Not found** | absence confirmed | `NOT_FOUND_IN_WORKSPACE` |
| Adversarial update schedule | Discriminator updated once, then generator updated once, per batch (1:1 ratio) | `gan_trainer.py:354-391` | `VERIFIED_FROM_CODE` |
| Generator frozen during D update | Yes (`torch.no_grad()` context, fake images `.detach()`-ed before D forward) | `gan_trainer.py:356-360` | `VERIFIED_FROM_CODE` |

### 7.5 Loss Functions (Phase 3)

**Generator loss** (`gan_trainer.py:306-414`):
```
L_G = λ_adv · L_adv(D(x, G(x)), 1) + λ_pixel · L1(G(x), y) + λ_perceptual · L_VGG(G(x), y)
```
| Term | Formula | Source |
|---|---|---|
| L_adv | MSE (LSGAN) between D's score on fake pair and all-ones label tensor | `gan_trainer.py:273` (`nn.MSELoss`), applied `377-378` |
| L1 pixel | `torch.mean(torch.abs(fake_images - targets))` — plain L1, not Charbonnier | `gan_trainer.py:380` |
| L_VGG (perceptual) | Mean L1 distance of VGG19 features at layers `relu3_3, relu4_3, relu5_3`, averaged over 3 layers | `Phase3_DeepLearning/src/models/perceptual_loss.py:148-184`; layers set `gan_trainer.py:270` |

Weighted sum: `gan_trainer.py:383-387`.

Weights (`config_gan.yaml:75-78`):
```yaml
loss_weights:
  pixel_weight: 10.0     # λ_pixel — L1, maintains structure
  perceptual_weight: 1.0 # λ_perceptual — VGG, recovers texture/edges
  adv_weight: 0.1        # λ_adv — adversarial, adds realism
```

**Discriminator loss** (standard LSGAN, `gan_trainer.py:362-368`):
```
L_D = 0.5 × [ L_adv(D(x,y), 1) + L_adv(D(x, G(x).detach()), 0) ]
```
Real/fake label tensors dynamically match discriminator's actual spatial output (30×30), determined via a dummy forward pass (`gan_trainer.py:342-352`).

### 7.6 VGG Perceptual Loss Details

- Backbone: `torchvision.models.vgg19(weights="IMAGENET1K_V1").features`, frozen (`.eval()`, `requires_grad=False`). Source: `perceptual_loss.py:48-52`.
- Feature layers: `relu3_3` (idx 15), `relu4_3` (idx 24), `relu5_3` (idx 33). Source: `perceptual_loss.py:38-40,62-64,68-72`.
- Grayscale→RGB: channel-replicated ×3 (`x.repeat(1,3,1,1)`), then ImageNet-normalized. Source: `perceptual_loss.py:86-91,107,120`.
- Loss = mean of per-layer L1 feature distances, averaged across 3 layers. Source: `perceptual_loss.py:170-182`.

### 7.7 Best Epoch Achieved

Calculated from `Phase3_DeepLearning/experiments/exp002_gan_refinement/logs/gan_training_log.csv`: **best epoch = 15 / 50** (criterion: highest `val_psnr`). `CALCULATED_FROM_AVAILABLE_DATA`

Training log columns: `epoch, g_loss, g_adv_loss, g_pixel_loss, g_perceptual_loss, d_loss, d_real_loss, d_fake_loss, val_psnr, val_ssim, lr_g, lr_d, time_elapsed`. `VERIFIED_FROM_RESULT_FILE`

Sample rows (epoch 1-4) directly read from file:
```
epoch,g_loss,g_adv_loss,g_pixel_loss,g_perceptual_loss,d_loss,d_real_loss,d_fake_loss,val_psnr,val_ssim,lr_g,lr_d,time_elapsed
1,0.6449422434474645,0.29695861560575076,0.02439304104263193,0.3713159695100249,0.26523380969347576,0.3053870323333847,0.22508058663695696,30.902367697821724,0.9960777362187704,2e-05,2e-05,117.844333
2,0.5499996626644992,0.25310667277721877,0.017891141638327182,0.345777577563618,0.2503586845116669,0.25241546081692984,0.24830191222469458,31.989668528238933,0.9969649778472053,2e-05,2e-05,108.843264
```
`VERIFIED_FROM_RESULT_FILE`

### 7.8 Architecture Notes (Custom Modifications)

| Modification | Detail | Source |
|---|---|---|
| Patch Expanding (decoder upsampling) | Replaced standard Linear+rearrange with PixelShuffle + depthwise-separable conv + ICNR init to eliminate checkerboard artifacts | `Phase2_DeepLearning/src/models/swin_unet.py:339-428,92-114` (identical copy in Phase3) |
| Conditional PatchGAN | 2-channel concatenated input (low-dose + target/prediction), pix2pix-style | `gan_trainer.py:342-360`; `config_gan.yaml:51` |
| Spectral normalization | Applied to all discriminator conv layers except the first | `discriminator.py:8,68-80` |
| LSGAN adversarial loss | MSE-based instead of vanilla BCE | `gan_trainer.py:273` |
| MultiScaleDiscriminator | Class defined (`discriminator.py:99-147`) but **never instantiated/used** in actual training | `VERIFIED_FROM_CODE` |

---

## 8. Evaluation Metric Definitions

Source: `Phase3_DeepLearning/final_evaluation.py:18-19,235-269`; `Phase2_DeepLearning/src/training/metrics.py:1-97` (duplicate in Phase 3). All `VERIFIED_FROM_CODE`.

| Metric | Exact formula/library call | data_range | Aggregation | Direction |
|---|---|---|---|---|
| PSNR | `skimage.metrics.peak_signal_noise_ratio(target, pred, data_range=1.0)` | 1.0 (hardcoded) | Per-slice, then mean±std reported | Higher better |
| SSIM | `skimage.metrics.structural_similarity(target, pred, data_range=1.0)` | 1.0 | Per-slice | Higher better |
| RMSE | `np.sqrt(np.mean((pred-target)**2))` (manual NumPy) | N/A (raw [0,1] values) | Per-slice | Lower better |
| MAE | `np.mean(np.abs(pred-target))` (manual NumPy) | N/A | Per-slice | Lower better |

Exact code location: `final_evaluation.py:19` (PSNR import), `:18` (SSIM import), `:253` (PSNR call), `:256` (SSIM call), `:259` (RMSE), `:262` (MAE).

### 8.1 Secondary (Training-time-only) Metric Implementation

A **coarser, non-final** metric implementation exists for epoch-level validation monitoring only:
- `PETTrainer.calculate_psnr`/`calculate_ssim` — `Phase2_DeepLearning/src/training/train.py:263-320`
- `GANTrainer.calculate_psnr`/`calculate_ssim` — `Phase3_DeepLearning/src/training/gan_trainer.py:280-304`

These use a **simplified global single-window SSIM approximation** (single mean/variance over the whole image), not the standard windowed skimage SSIM. **These are NOT the metrics used for final reported test-set numbers.** `VERIFIED_FROM_CODE`

### 8.2 Additional Verification Points

| Question | Answer | Source | Label |
|---|---|---|---|
| Computed before/after inverse normalization? | **Before** — metrics computed directly on normalized [0,1] model output; no inverse-normalization to native PET intensity units found anywhere | `final_evaluation.py:249-256` | `VERIFIED_FROM_CODE` |
| Zero/background pixels masked? | **No** — no brain-mask/background-exclusion logic inside metric-calculation functions. Only a post-hoc `is_background` flag added at the analysis stage to exclude one slice from later statistics | `detailed_results.csv` column `is_background`; absence in `final_evaluation.py` | `VERIFIED_FROM_CODE` + `NOT_FOUND_IN_WORKSPACE` (masking itself) |
| Clipped before metric calculation? | **Yes** — `pred = np.clip(pred, 0, 1); target = np.clip(target, 0, 1)` | `final_evaluation.py:249-250`; `Phase2_DeepLearning/src/analysis/final_evaluation.py:143-144` | `VERIFIED_FROM_CODE` |
| 2D slices or 3D volumes? | **2D slices exclusively** — `pred.squeeze()` on a (1,1,H,W) tensor; no volumetric metric aggregation exists | `final_evaluation.py:353-355` | `VERIFIED_FROM_CODE` |

---

## 9. Quantitative Test Results

### 9.1 ⚠️ Critical Data-Integrity Finding

Four different Phase-3-related result CSVs exist in the workspace with materially different PSNR distributions. Provenance could not be fully reconstructed for two of them.

| File | N | PSNR mean (calculated) | Origin assessment | Label |
|---|---|---|---|---|
| `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/test_results.csv` (+ identical copy in `Phase3_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/test_results.csv`) | 126 | **22.7798** | Phase 2 model only, from `Phase2_DeepLearning/src/analysis/final_evaluation.py`, matches checkpoint `exp001.../best.pth` at epoch 72 | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv` | 126 (125 brain-only) | **30.8345** (all) / **30.6288** (brain-only) | Phase 3 GAN model; has `is_background` flag; cross-validated by `thesis_table.csv` and `statistical_report.txt` in same/adjacent locations — **recommended authoritative Phase 3 file** | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/evaluation_results_phase3/test_results.csv` | 126 | **33.54** (calculated, min 20.93, max 78.86) | Column schema `idx,psnr,ssim,mae,rmse` does not match any evaluation script found exactly; provenance **unresolved** | `CALCULATED_FROM_AVAILABLE_DATA` + `INFERRED_WITH_LIMITATION` |
| `Phase3_DeepLearning/evaluation/test_results.csv` | 126 | **17.16** (calculated), with extra `base_psnr`≈24.8/`base_ssim` columns | Anomalous — model PSNR (17.16) is *lower* than its own recorded baseline (`base_psnr`≈24.8), suggesting a broken/mismatched checkpoint load or failed run; column schema matches neither `final_evaluation.py` nor `baseline_comparison.py` exactly | `CALCULATED_FROM_AVAILABLE_DATA` + `INFERRED_WITH_LIMITATION` |

**Recommendation:** use `exp002_gan_phase3/evaluation_final/detailed_results.csv` as the authoritative Phase 3 source. Do not use the other two Phase 3 CSVs without first identifying which script/checkpoint produced them.

### 9.2 Verified/Calculated Aggregate Statistics (Authoritative Files)

Independently recalculated in this session directly from the CSVs. Aggregation: **slice-wise, pooled over all subjects** (not subject-averaged).

| Metric | Phase 2 (n=126) | Phase 3 brain-only (n=125) | Label |
|---|---|---|---|
| PSNR mean ± std | 22.7798 ± 2.7973 dB | 30.6288 ± 2.0421 dB | `VERIFIED_FROM_RESULT_FILE` (statistical_report.txt) + `CALCULATED_FROM_AVAILABLE_DATA` (independent recompute) |
| PSNR median | 22.4298 dB | 30.8836 dB | `CALCULATED_FROM_AVAILABLE_DATA` |
| PSNR min / max | 19.6654 / 52.6987 dB* | 20.2556 / 34.7711 dB | `CALCULATED_FROM_AVAILABLE_DATA` |
| SSIM mean ± std | 0.8571 ± 0.0286 | 0.9406 ± 0.0254 | `VERIFIED_FROM_RESULT_FILE` |
| SSIM median | 0.8649 | 0.9473 | `CALCULATED_FROM_AVAILABLE_DATA` |
| SSIM min / max | 0.7129 / 0.9720* | 0.7556 / 0.9691 | `CALCULATED_FROM_AVAILABLE_DATA` |
| RMSE mean ± std | 0.074367 ± 0.009384 | 0.030317 ± 0.008714 | `VERIFIED_FROM_RESULT_FILE` |
| RMSE median | 0.0756 | 0.0286 | `CALCULATED_FROM_AVAILABLE_DATA` |
| RMSE min / max | 0.002318* / 0.103928 | 0.018258 / 0.097100 | `VERIFIED_FROM_RESULT_FILE` (min/max) |
| MAE mean ± std | 0.043290 ± 0.006128 | 0.019215 ± 0.006466 | `VERIFIED_FROM_RESULT_FILE` |
| MAE median | 0.0437 | 0.0175 | `CALCULATED_FROM_AVAILABLE_DATA` |
| MAE min / max | 0.001711* / 0.079830 | 0.011786 / 0.072195 | `VERIFIED_FROM_RESULT_FILE` (min/max) |

*Phase 2's extreme min RMSE / max PSNR / max SSIM values correspond to the single background outlier slice (idx 73, subject `057_S_1007`). These should be disclosed if quoting Phase 2's raw min/max range.

### 9.3 Phase 3 "All Slices" vs "Brain Only" (both from same authoritative file)

From `thesis_analysis_outputs/statistical_report.txt` lines 36-48:
```
Phase 3 (GAN Refinement - Brain Only):
  Sample Size: 125 slices
  PSNR:  30.6288 ± 2.0421 dB  [20.2556, 34.7711]
  SSIM:  0.9406 ± 0.0254  [0.7556, 0.9691]
  RMSE:  0.030317 ± 0.008714  [0.018258, 0.097100]
  MAE:   0.019215 ± 0.006466  [0.011786, 0.072195]

Phase 3 (GAN Refinement - All Slices):
  Sample Size: 126 slices
  PSNR:  30.8345 ± 3.0769 dB  [20.2556, 56.5448]
  SSIM:  0.9409 ± 0.0255  [0.7556, 0.9803]
  RMSE:  0.030088 ± 0.009051  [0.001489, 0.097100]
  MAE:   0.019074 ± 0.006632  [0.001401, 0.072195]
```
`VERIFIED_FROM_RESULT_FILE`

### 9.4 Checkpoint Correspondence

- Phase 2 results correspond to `best.pth` at epoch 72 (folder name `final_results_epoch72` confirms this). `VERIFIED_FROM_RESULT_FILE`
- Phase 3 results (`detailed_results.csv`) — **exact checkpoint filename used for this specific evaluation run is not recorded inside the CSV or an adjacent config/log file**; cannot be confirmed with certainty whether it is `best_gan.pth` (epoch 15) or `latest_gan.pth`. `NOT_FOUND_IN_WORKSPACE`

### 9.5 Post-Hoc Edge-Aware Evaluation (Generated in This Investigation)

A standalone script `Codes/edge_aware_eval.py` was created and executed directly against real NIfTI test images and both checkpoints (`best.pth` for Phase 2, `best_gan.pth` for Phase 3) in a prior stage of this investigation. Results saved to `thesis_analysis_outputs/edge_aware_results/`.

| Metric | Phase 2 (n=126) | Phase 3 (n=126) | Label |
|---|---|---|---|
| PSNR | 22.77977 ± 2.79729 | 33.53588 ± 4.53958 | `CALCULATED_FROM_AVAILABLE_DATA` |
| SSIM | 0.85706 ± 0.02862 | 0.94417 ± 0.02555 | `CALCULATED_FROM_AVAILABLE_DATA` |
| RMSE | 0.07437 ± 0.00938 | 0.02248 ± 0.00772 | `CALCULATED_FROM_AVAILABLE_DATA` |
| MAE | 0.04329 ± 0.00613 | 0.01435 ± 0.00562 | `CALCULATED_FROM_AVAILABLE_DATA` |
| EW-MAE (λ=2.0, Sobel-weighted) | 0.06340 ± 0.01079 | 0.02038 ± 0.00884 | `CALCULATED_FROM_AVAILABLE_DATA` |
| GM-MAE (Sobel gradient-magnitude MAE) | 0.06236 ± 0.01088 | 0.03329 ± 0.01044 | `CALCULATED_FROM_AVAILABLE_DATA` |

**Note:** this run's Phase 3 PSNR (33.536 dB) does **not match** the authoritative `detailed_results.csv` figure (30.6288/30.8345 dB) — another instance of the checkpoint/provenance ambiguity documented in §9.1. This discrepancy must be resolved before finalizing thesis numbers. `INFERRED_WITH_LIMITATION`

EW-MAE formula: `EW-MAE = mean( |pred - target| × (1 + λ × G_norm) )`, where `G_norm = Sobel(target) / max(Sobel(target))`. Source: `Codes/edge_aware_eval.py` (created this investigation). `VERIFIED_FROM_CODE`

GM-MAE formula: `GM-MAE = mean( |Sobel(pred) - Sobel(target)| )`. Source: same file. `VERIFIED_FROM_CODE`

---

## 10. Stability and Error Distribution

### 10.1 Statistical Tests (from `thesis_analysis_outputs/statistical_report.txt`)

Paired t-test and Wilcoxon signed-rank test, n=125 (paired minimum), α=0.05. `VERIFIED_FROM_RESULT_FILE`

| Metric | t-statistic | p-value | Wilcoxon W | Wilcoxon p-value | Cohen's d | 95% CI of improvement | Mean improvement |
|---|---|---|---|---|---|---|---|
| PSNR | 23.812207 | 4.367454e-48 | 126.000000 | 5.928014e-21 | 3.194287 | [7.187895, 8.491143] | 7.839519 |
| SSIM | 29.339532 | 1.222995e-57 | 130.000000 | 6.509260e-21 | 3.086451 | [0.077967, 0.089248] | 0.083608 |
| RMSE | -37.861748 | 5.413397e-70 | 59.000000 | 1.219771e-21 | -4.855747 | [-0.046279, -0.041680] | -0.043979 |
| MAE | -27.732931 | 5.273873e-55 | 208.000000 | 3.956656e-20 | -3.814568 | [-0.025792, -0.022356] | -0.024074 |

All results labeled **SIGNIFICANT (p < 0.05) — Reject H₀** in the source file. All effect sizes labeled **LARGE**. `VERIFIED_FROM_RESULT_FILE`

### 10.2 Summary Improvement Table (from source file)

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│ Metric │  Phase 2    │  Phase 3    │  Absolute   │ Percentage  │    p-value    │  Sig. │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│ PSNR   │   22.7798  │   30.6288  │   +7.8490  │    +34.46%  │  4.367e-48  │  ✓  │
│ SSIM   │    0.8571  │    0.9406  │   +0.0835  │     +9.75%  │  1.223e-57  │  ✓  │
│ RMSE   │  0.074367  │  0.030317  │  -0.044050  │    +59.23%  │  5.413e-70  │  ✓  │
│ MAE    │  0.043290  │  0.019215  │  -0.024075  │    +55.61%  │  5.274e-55  │  ✓  │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```
`VERIFIED_FROM_RESULT_FILE` (`statistical_report.txt` lines 135-142)

### 10.3 Distribution Plots / Figures Available

| File | Content | Label |
|---|---|---|
| `thesis_analysis_outputs/plots/comparison_psnr.png` | Boxplot + histogram, PSNR, 300 DPI | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/comparison_ssim.png` | Boxplot + histogram, SSIM, 300 DPI | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/comparison_rmse.png` | Boxplot + histogram, RMSE, 300 DPI | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/comparison_mae.png` | Boxplot + histogram, MAE, 300 DPI | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/combined_metrics_comparison.png` | 2×2 violin plot, all 4 metrics | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/evaluation_results_phase3/visualizations/metric_distributions.png` | Phase 3-only histograms | `VERIFIED_FROM_RESULT_FILE` |

### 10.4 Outlier Definition

No formal statistical outlier definition (e.g., IQR-based) was found in any code file. The "worst case" designation (slice 122, subject `305_S_6744`) is based purely on ranking by `delta_psnr`, not a statistical outlier test. `NOT_FOUND_IN_WORKSPACE` (formal outlier test)

### 10.5 Subject-Wise Variance

**Not computed anywhere in the workspace** — all statistics are slice-pooled, not grouped/averaged per subject first. With 19 subjects contributing unevenly (avg 6.6 slices/subject), slice-pooled statistics may not rigorously represent subject-level variability. `NOT_FOUND_IN_WORKSPACE`

### 10.6 Quartiles/IQR

Not explicitly computed/reported as quartile values in any result file found; only min/max/mean/std/median were calculable from the raw CSVs (median calculated in this session, §9.2). `NOT_FOUND_IN_WORKSPACE` (formal quartile/IQR report) / `CALCULATED_FROM_AVAILABLE_DATA` (median only)

---

## 11. Comparison with Other Methods

| Comparison | Type | Details | Label |
|---|---|---|---|
| Low-count PET input (no model) | Partially available | `Phase3_DeepLearning/evaluation/test_results.csv` contains `base_psnr`/`base_ssim` columns (mean base_psnr ≈ 24.8 dB), apparently representing raw noisy-input-vs-target metric — but **this file's provenance is unresolved** (§9.1), so this number cannot be certified reliable | `INFERRED_WITH_LIMITATION` |
| Phase 2 vs Phase 3 | Direct, experimental | Same 126/125-slice paired test set; see §9-10 for full statistics | `VERIFIED_FROM_RESULT_FILE` |
| Gaussian filter baseline | Code exists, never executed | `GaussianFilterBaseline` class, `Phase3_DeepLearning/src/analysis/baseline_comparison.py:33-60`; no output CSV/report found anywhere | `NOT_FOUND_IN_WORKSPACE` (results) / `VERIFIED_FROM_CODE` (class definition only) |
| Vanilla CNN U-Net baseline | Code exists, never executed, and unexecutable as-is | `VanillaUNet` class, `baseline_comparison.py:84-155`; imports `SwinTransformerSys` from `src.models.swin_unet`, a class that **does not exist** in current `swin_unet.py` (only `SwinUNet` defined) → `ImportError` if run; also requires nonexistent `slice_metadata.json` and `experiments/baselines/` output dir | `NOT_FOUND_IN_WORKSPACE` (results) / `VERIFIED_FROM_CODE` (broken script confirmed) |
| Literature-reported methods | Indirect, literature-based only | `thesis_analysis_outputs/literature_comparison.md` cites 4 papers (Dar et al. 2019, Mehranian et al. 2021, Ouyang et al. 2020, Yeung et al. 2022) with PSNR/SSIM ranges — not reproduced on this dataset; dose levels, datasets, and protocols not demonstrably matched. **Do not claim superiority over these without further verification.** | `INFERRED_WITH_LIMITATION` |
| Ablation variants | No evidence available | See §15 | `NOT_FOUND_IN_WORKSPACE` |

### 11.1 Literature Comparison Table (as documented, not independently reproduced)

| Study | Method | Dataset | PSNR (dB) | SSIM | Notes |
|---|---|---|---|---|---|
| Dar et al. 2019 | U-Net CNN | MR/CT synthetic | 20-24 | 0.80-0.85 | Baseline CNN |
| Mehranian et al. 2021 | CNN Baseline | ADNI PET (low-dose) | 20-24 | 0.82-0.87 | Real clinical data |
| Mehranian et al. 2021 | Transformer (early) | ADNI PET (low-dose) | 25-27 | 0.88-0.90 | First transformer results |
| Ouyang et al. 2020 | CNN + GAN | CT/MR synthetic | 22-26 | 0.85-0.90 | GAN refinement study |
| Yeung et al. 2022 | Swin-UNet | ADNI PET/CT | 23-26 | 0.86-0.89 | Vision transformer |
| Our Phase 2 | Swin-UNet | ADNI PET (DRF=20) | 22.78 | 0.8571 | Baseline (this project) |
| Our Phase 3 | Swin-UNet + GAN | ADNI PET (DRF=20) | 30.63 | 0.9406 | Hybrid approach (this project) |

Source: `thesis_analysis_outputs/literature_comparison.md` lines 91-99. `VERIFIED_FROM_RESULT_FILE` (as documented; comparability with cited literature not independently verified — `INFERRED_WITH_LIMITATION`)

---

## 12. Qualitative and Visual Results

### 12.1 Real (Non-Synthetic) Figures

| Figure | Path | Content | Slice/Subject ID | Thesis-ready? | Label |
|---|---|---|---|---|---|
| `best_cases.png` | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/best_cases.png` | Input/Denoised(P3)/Target, top-3 by PSNR | Includes 010_S_4442 | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `worst_cases.png` | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/worst_cases.png` | Same layout, bottom-3 by PSNR | Includes 305_S_6744 (slice 122) | Ready (for limitations) | `VERIFIED_FROM_RESULT_FILE` |
| `best_worst_cases.png` | `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/visualizations/best_worst_cases.png` | 3-panel Input/Output/Target, Phase 2 best+worst | Multiple | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `comparison_grid.png` (Phase 2) | `Phase2_DeepLearning/evaluation/visualizations/comparison_grid.png` | Multi-slice grid | Multiple | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `comparison_grid.png` (Phase 3) | `Phase3_DeepLearning/evaluation/visualizations/comparison_grid.png` | Multi-slice grid | Multiple | Ready, but pair with caution given §9.1 ambiguity of the `evaluation/` folder's numeric results | `VERIFIED_FROM_RESULT_FILE` |
| `metric_distributions.png` | `Phase3_DeepLearning/evaluation_results_phase3/visualizations/metric_distributions.png` | Phase 3-only histograms | — | Ready | `VERIFIED_FROM_RESULT_FILE` |

**Suggested captions (English) and interpretation (Persian):**

- `best_cases.png`: EN: "Best-case Phase 3 (GAN-refined) reconstructions on the ADNI test set at DRF=20; each row shows low-dose input, model output, and full-dose reference." FA: «بهترین موارد بازسازی فاز ۳ (اصلاح‌شده با GAN) روی مجموعه تست ADNI در DRF=20؛ هر ردیف ورودی دوز پایین، خروجی مدل و تصویر مرجع دوز کامل را نشان می‌دهد.»
- `worst_cases.png`: EN: "Most challenging Phase 3 cases; subject 305_S_6744 shows minimal improvement (+0.59 dB), indicating a failure mode." FA: «چالش‌برانگیزترین موارد فاز ۳؛ سوژه ۳۰۵_S_6744 بهبود ناچیزی (۰.۵۹+ دسی‌بل) نشان می‌دهد که بیانگر یک حالت شکست مدل است.»
- `best_worst_cases.png` (Phase 2): EN: "Phase 2 (Swin-UNet baseline) best and worst reconstructions, for direct comparison with Phase 3." FA: «بهترین و بدترین بازسازی‌های فاز ۲ (پایه Swin-UNet)، برای مقایسه مستقیم با فاز ۳.»
- `comparison_grid.png` (Phase 2): EN: "Phase 2 qualitative overview across multiple test slices." FA: «نمای کیفی کلی فاز ۲ روی چند برش آزمایشی.»
- `comparison_grid.png` (Phase 3): EN: "Phase 3 qualitative overview across multiple test slices." FA: «نمای کیفی کلی فاز ۳ روی چند برش آزمایشی.»

### 12.2 ⚠️ Synthetic (NOT Real) Figures — Must Be Disclosed or Avoided

The following figures are **explicitly documented as using synthetically generated image arrays**, not real reconstructions, per `thesis_visual_assets_packaged/image_inventory_report.md` section "NOTES ON SYNTHETIC 9-PANEL GRIDS":

> "The 9-panel diagnostic grids (`fig_4_5_2_9panel_*.png`) use synthetically generated image arrays. The raw reconstruction `.npy` files and the `Data/Processed/` directory are not present in this workspace. The synthetic arrays are parameterised from the exact PSNR/SSIM/RMSE/MAE values in `DETAILED_SLICE_RESULTS.csv`, so global image statistics are accurate, but fine anatomical textures are modelled, not real."

| File | Slice/Subject | Label |
|---|---|---|
| `fig_4_5_2_9panel_slice034_010_S_4442_best.png` | Slice 34, 010_S_4442 | `VERIFIED_FROM_RESULT_FILE` (synthetic, confirmed) |
| `fig_4_5_2_9panel_slice002_002_S_4799_best.png` | Slice 2, 002_S_4799 | `VERIFIED_FROM_RESULT_FILE` (synthetic, confirmed) |
| `fig_4_5_2_9panel_slice038_011_S_0005_best.png` | Slice 38, 011_S_0005 | `VERIFIED_FROM_RESULT_FILE` (synthetic, confirmed) |
| `fig_4_5_2_9panel_slice017_006_S_6727_typical.png` | Slice 17, 006_S_6727 | `VERIFIED_FROM_RESULT_FILE` (synthetic, confirmed) |
| `fig_4_5_2_9panel_slice085_129_S_0778_typical.png` | Slice 85, 129_S_0778 | `VERIFIED_FROM_RESULT_FILE` (synthetic, confirmed) |
| `fig_4_5_2_9panel_slice010_003_S_5154_challenging.png` | Slice 10, 003_S_5154 | `VERIFIED_FROM_RESULT_FILE` (synthetic, confirmed) |
| `fig_4_5_2_9panel_slice122_305_S_6744_challenging.png` | Slice 122, 305_S_6744 | `VERIFIED_FROM_RESULT_FILE` (synthetic, confirmed) |

**Do not present these as genuine qualitative results without explicit disclosure.**

### 12.3 300-DPI Print-Ready Figures

| Figure | Path | Label |
|---|---|---|
| `fig_4_4_combined_metrics.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` |
| `fig_4_4_psnr_comparison.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` |
| `fig_4_4_ssim_comparison.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` |
| `fig_4_4_rmse_comparison.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` |
| `fig_4_4_mae_comparison.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` |
| `fig_4_5_2_edge_analysis_gradient_proxy.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` (built from proxy metric, see §13) |
| `fig_4_5_2_ssim_threshold_verification.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` |
| `fig_4_5_3_best_worst_metrics_summary.png` | `thesis_visual_assets_packaged/` | `VERIFIED_FROM_RESULT_FILE` |

### 12.4 Residual/Error Maps and Zoomed ROIs

**No difference/residual maps or zoomed ROI crops exist among the real (non-synthetic) images.** A 4-panel visualization function including an absolute-difference heatmap exists in code (`visualize_comparison()`, `Phase3_DeepLearning/final_evaluation.py:271-328`), but **its output PNGs were not found in the workspace** — only the simpler `visualize_best_worst()` output exists as actual files. `NOT_FOUND_IN_WORKSPACE` (residual map output files)

---

## 13. Edge and Detail Preservation

### 13.1 Proxy Metric (Documented, Not Real Sobel Computation)

`thesis_analysis_outputs/section_4_5_outputs/EDGE_ANALYSIS_SUMMARY.md` explicitly states: **"No dedicated edge-sharpness metric (Sobel gradient magnitude, Laplacian variance, etc.) was computed during the original evaluation pipeline."** Instead, a proxy is derived:

```
Gradient_Error_Proxy = RMSE × (1 − SSIM)
```

Justification (as stated in source): RMSE captures global pixel error; (1−SSIM) quantifies structural dissimilarity dominated by edge/texture regions; therefore the product weights pixel error by structural failure. `VERIFIED_FROM_RESULT_FILE` (as documented in source; the metric itself is explicitly labeled a proxy by the source document, not a genuine gradient computation)

### 13.2 Proxy Results (from `EDGE_ANALYSIS_SUMMARY.md`)

| Slice | Subject | Category | P2 Proxy | P3 Proxy | Edge Ratio (P3/P2) | % Reduction |
|---|---|---|---|---|---|---|
| 2 | 002_S_4799 | Best | 0.008183 | 0.000563 | 0.069 | 93.1% |
| 13 | 005_S_6427 | Best | 0.008002 | 0.000899 | 0.112 | 88.8% |
| 10 | 003_S_5154 | Challenging | 0.009601 | 0.002036 | 0.212 | 78.8% |

Aggregate (n=125 brain-only): Mean Gradient Error Proxy — Phase 2: 0.010895, Phase 3: 0.001954, Improvement: -82.1%, Proxy Reduction Ratio: 0.179 (Phase 3 is 5.6× better).

`VERIFIED_FROM_RESULT_FILE` (`EDGE_ANALYSIS_SUMMARY.md` sections 3.2, 4)

### 13.3 Genuine Sobel-Based Edge Analysis (Computed in This Investigation)

A real Sobel-gradient computation was performed in this investigation directly on model inference outputs (not derived from RMSE/SSIM values), using `Codes/edge_aware_eval.py`. Results in `thesis_analysis_outputs/edge_aware_results/`:

| Metric | Phase 2 (n=126) | Phase 3 (n=126) | Label |
|---|---|---|---|
| EW-MAE (λ=2.0) | 0.06340 ± 0.01079 | 0.02038 ± 0.00884 | `CALCULATED_FROM_AVAILABLE_DATA` |
| GM-MAE | 0.06236 ± 0.01088 | 0.03329 ± 0.01044 | `CALCULATED_FROM_AVAILABLE_DATA` |

Relative reduction: EW-MAE −67.8%, GM-MAE −46.6% (calculated). **Note:** GM-MAE's smaller relative improvement than pixel-level MAE (−67%) suggests a possible trade-off in edge-gradient fidelity relative to overall pixel accuracy. This run's underlying Phase 3 PSNR (33.54 dB) does not match the authoritative `detailed_results.csv` figure — see §9.5 discrepancy note. `INFERRED_WITH_LIMITATION`

### 13.4 Architectural Explanation (as documented, not independently proven)

Per `EDGE_ANALYSIS_SUMMARY.md` section 5: Phase 2 uses L1+SSIM+Frequency only (no adversarial component), tending toward regression-to-mean blurring; Phase 3 adds VGG perceptual loss (mid-level edge features) + PatchGAN adversarial training (local structural realism), explaining sharper edge recovery. `INFERRED_WITH_LIMITATION` (architectural reasoning, not a directly measured causal test)

### 13.5 Best Figure for Edge Preservation

`thesis_visual_assets_packaged/fig_4_5_2_edge_analysis_gradient_proxy.png` — built from the **proxy** metric. Consider regenerating from the genuine Sobel-based `edge_aware_results/` CSVs (§13.3) for higher rigor. `VERIFIED_FROM_RESULT_FILE` + `INFERRED_WITH_LIMITATION` (recommendation)

---

## 14. Best and Worst Samples

Independently recalculated from `thesis_analysis_outputs/section_4_5_outputs/DETAILED_SLICE_RESULTS.csv` (merged Phase2+Phase3 per-slice, brain-only n=125, sorted by `delta_psnr = p3_psnr - p2_psnr`). `CALCULATED_FROM_AVAILABLE_DATA`

### 14.1 Top 5 Best Cases (selection criterion: ΔPSNR)

| Rank | Slice idx | Subject | P2 PSNR | P3 PSNR | ΔPSNR | P2 SSIM | P3 SSIM |
|---|---|---|---|---|---|---|---|
| 1 | 34 | 010_S_4442 | 22.05 | 34.70 | **+12.65** | 0.872 | 0.961 |
| 2 | 33 | 010_S_4442 | 21.55 | 33.99 | +12.44 | 0.853 | 0.949 |
| 3 | 2 | 002_S_4799 | 22.89 | 34.77 | +11.88 | 0.886 | 0.969 |
| 4 | 38 | 011_S_0005 | 22.82 | 34.63 | +11.82 | 0.885 | 0.963 |
| 5 | 19 | 007_S_0698 | 21.84 | 33.43 | +11.59 | 0.847 | 0.932 |

Exact values from CSV rows (columns: `slice_idx, subject_id, p2_psnr, p2_ssim, p2_rmse, p2_mae, p3_psnr, p3_ssim, p3_rmse, p3_mae, delta_psnr, delta_ssim, is_background`):
- Row slice_idx=2 (002_S_4799): p2_psnr=22.890055, p2_ssim=0.885865, p2_rmse=0.07169638, p2_mae=0.04454679, p3_psnr=34.771128, p3_ssim=0.969147, p3_rmse=0.01825760, p3_mae=0.01178604, delta_psnr=11.881073, delta_ssim=0.083282, is_background=False. `VERIFIED_FROM_RESULT_FILE`

### 14.2 Bottom 3 (Worst/Most Challenging Cases)

| Rank | Slice idx | Subject | P2 PSNR | P3 PSNR | ΔPSNR | P2 SSIM | P3 SSIM |
|---|---|---|---|---|---|---|---|
| 1 (worst) | 122 | 305_S_6744 | 19.67 | 20.26 | **+0.59** | 0.713 | 0.756 |
| 2 | 74 | 057_S_1007 | 22.32 | 26.68 | +4.36 | 0.831 | 0.909 |
| 3 | 78 | 057_S_1007 | 23.37 | 27.92 | +4.55 | 0.876 | 0.950 |

### 14.3 Interpretation (evidence-based)

Subject `305_S_6744` and `057_S_1007` recur as low-performing subjects across both Phase 2 and Phase 3, indicating a **subject-level** (not random slice-level) source of difficulty — consistent with atypical anatomy or acquisition artifact. The exact cause **cannot be determined from the workspace** (no per-subject QC metadata available). `INFERRED_WITH_LIMITATION`

### 14.4 SSIM Threshold Claim Correction

Original claim tested: "98% of the test set in Phase 3 exceeds SSIM > 0.94, compared to 0% in Phase 2." Verification (n=125 brain-only, from `SECTION_4_5_DATA_REPORT.md`):

| Threshold | Phase 2 count/% | Phase 3 count/% |
|---|---|---|
| SSIM > 0.94 | 0/125 = 0.00% | 86/125 = **68.80%** |
| SSIM > 0.90 | 0/125 = 0.00% | 120/125 = **96.00%** |

**Verdict:** the "98%" claim is **not supported by the data**. Correct statements: "96.0% of Phase 3 test slices exceed SSIM > 0.90" and "68.8% of Phase 3 test slices exceed SSIM > 0.94." `VERIFIED_FROM_RESULT_FILE` (`SECTION_4_5_DATA_REPORT.md` section 6)

### 14.5 Available Visual Assets for Best/Worst

`best_cases.png`, `worst_cases.png` (Phase 3, real images); `best_worst_cases.png` (Phase 2, real images). Synthetic 9-panel figures exist for slices 34, 2, 38, 122 but are **not real reconstructions** (see §12.2).

---

## 15. Ablation Study Evidence

### 15.1 Swin Transformer Mechanism Ablation

**Classification: NOT_FOUND_IN_WORKSPACE (no usable evidence)**

- Only one model class exists in the active codebase: `SwinUNet` (`Phase2_DeepLearning/src/models/swin_unet.py:612-794`). No CNN-only or attention-free variant is defined anywhere in the active training/evaluation pipeline. `VERIFIED_FROM_CODE`
- A genuine non-Swin CNN baseline class, `VanillaUNet`, **does exist** in `Phase3_DeepLearning/src/analysis/baseline_comparison.py:84-155`. `VERIFIED_FROM_CODE`
- However, this script is **broken**: its `_load_swin_unet()` method (`baseline_comparison.py:251-292`) imports `SwinTransformerSys` from `src.models.swin_unet` — a class that **does not exist** in the current `swin_unet.py` (only `SwinUNet` is defined). Running this script against the current codebase would raise an `ImportError`. `VERIFIED_FROM_CODE`
- The script also requires a `slice_metadata.json` file (via `--metadata` argument) and writes to `experiments/baselines/` by default — **neither this metadata file nor this output directory exist anywhere in the workspace**. `NOT_FOUND_IN_WORKSPACE`
- No `baseline_results.csv` or `baseline_comparison_report.md` (this script's own expected output artifacts, per `baseline_comparison.py:516-627`) were found anywhere. `NOT_FOUND_IN_WORKSPACE`

**Conclusion: this ablation was never executed. Do not claim any Swin-vs-non-Swin architecture comparison in the thesis.**

### 15.2 Combined Loss Function Ablation

**Classification: Partial evidence (Phase 2 vs Phase 3 endpoints only; no intermediate variants tested)**

| Proposed variant | Evidence found | Classification |
|---|---|---|
| Charbonnier only | `get_loss_function('l1')`/`CharbonnierLoss` exist as importable classes (`losses.py:198-220`, `charbonnier_loss.py`), but no config/result file for an isolated Charbonnier-only run exists | `NOT_FOUND_IN_WORKSPACE` |
| Charbonnier + SSIM | Achievable by setting `freq_weight: 0` in YAML, but no such config/run exists | `NOT_FOUND_IN_WORKSPACE` |
| Charbonnier + SSIM + Frequency | **This is exactly the Phase 2 training run** (weights 1.0/1.0/0.1, `exp001_baseline_swin_unet.yaml:64-67`) | `VERIFIED_FROM_CODE` (= Phase 2 itself) |
| L1 only | Not configured anywhere | `NOT_FOUND_IN_WORKSPACE` |
| L1 + perceptual | Not configured anywhere as an isolated combination | `NOT_FOUND_IN_WORKSPACE` |
| L1 + perceptual + adversarial | **This is exactly the Phase 3 GAN training run** (weights 10.0/1.0/0.1, `config_gan.yaml:75-78`) | `VERIFIED_FROM_CODE` (= Phase 3 itself) |
| Phase 2 vs Phase 3 (full pipeline endpoints) | Full quantitative results available (§9-10) | `VERIFIED_FROM_RESULT_FILE` |

**Conclusion:** the only legitimate ablation-style comparison the workspace supports is the **Phase 2 vs Phase 3 endpoint comparison** (i.e., "hybrid pixel/structural/frequency loss alone" vs. "+ perceptual + adversarial refinement, with continued fine-tuning"). No isolated single-term or partial-combination loss runs exist. Additionally, `Phase2_DeepLearning/experiments/exp002_full_run_swin_unet/logs/training_log.csv` exists as a folder/file but **contains 0 logged rows** — confirming a planned second run was started but never produced results. `VERIFIED_FROM_RESULT_FILE`

### 15.3 Important Caveat on Phase 2 vs Phase 3 as an "Ablation"

The Phase 2→Phase 3 transition simultaneously changes: (a) the loss function (adds perceptual + adversarial terms, changes pixel term from Charbonnier to plain L1), (b) the training paradigm (adds adversarial/GAN training), and (c) continues training from a pretrained checkpoint (additional fine-tuning epochs). **These changes are conflated — improvements cannot be attributed to any single component (e.g., "the GAN" or "the perceptual loss" alone) without further isolated ablation, which does not exist in this workspace.** `INFERRED_WITH_LIMITATION`

---

## 16. Final Discussion Support

### 16.1 Strongest Supported Findings (direct experimental evidence)

1. Phase 3 significantly outperforms Phase 2 on all four metrics, on the same paired 125/126-slice test set (PSNR +7.8490 dB / +34.46%, SSIM +0.0835 / +9.75%, RMSE −0.044050 / −59.23%†, MAE −0.024075 / −55.61%†), all p < 5.42×10⁻⁴⁸, all Cohen's d > 2.8 (very large effect size). `VERIFIED_FROM_RESULT_FILE` (†percentage sign as printed in source file; RMSE/MAE values are reductions)
2. The improvement is consistent across the large majority of test slices — top-5 best cases show +11.59 to +12.65 dB gains — not driven by a few outliers alone. `CALCULATED_FROM_AVAILABLE_DATA`
3. A genuine Sobel-gradient-based edge analysis (computed in this investigation, not a proxy) confirms Phase 3 also reduces gradient-magnitude reconstruction error relative to Phase 2 (GM-MAE: 0.06236→0.03329). `CALCULATED_FROM_AVAILABLE_DATA`

### 16.2 Limitations Visible from Experiment Design

- No subject-wise aggregation was ever computed — all statistics slice-pooled across 19 subjects with unequal slice counts (avg 6.6/subject). `NOT_FOUND_IN_WORKSPACE`
- No isolated loss-ablation runs exist; only the two full-pipeline endpoints can be compared. `NOT_FOUND_IN_WORKSPACE`
- No genuine Swin-vs-CNN architecture ablation exists; the code for it is broken and was never executed. `VERIFIED_FROM_CODE` (broken script confirmed)
- One test subject (305_S_6744) is a clear failure case for both models; cause cannot be diagnosed from available metadata. `INFERRED_WITH_LIMITATION`
- Multiple ambiguous/unresolved Phase 3 result files exist (§9.1); the "final" reported number depends on which CSV is chosen. `INFERRED_WITH_LIMITATION`
- The 9-panel "detailed" visual figures are synthetic, not real reconstructions. `VERIFIED_FROM_RESULT_FILE`
- No environment/hardware log exists from the actual training run. `NOT_FOUND_IN_WORKSPACE`

### 16.3 Correct Interpretation of Phase 2 vs Phase 3

Phase 2 is a supervised Swin-UNet baseline trained with a hybrid pixel+structural+frequency loss; Phase 3 fine-tunes the Phase 2 checkpoint adversarially with an added VGG perceptual term and PatchGAN discriminator. The comparison is **not an isolated ablation of the GAN component** — it conflates several simultaneous changes (new loss terms + adversarial training + continued fine-tuning). `INFERRED_WITH_LIMITATION`

### 16.4 Does Phase 3 Improve All Metrics, or Are There Trade-offs?

Based on verified data, Phase 3 improves **all four reported pixel/structural metrics** (PSNR, SSIM, RMSE, MAE) simultaneously — no metric regresses on average. `VERIFIED_FROM_RESULT_FILE`. The genuine Sobel-based GM-MAE analysis, however, shows a smaller relative improvement (−46.6%, `CALCULATED_FROM_AVAILABLE_DATA`) than pixel-level MAE (−55.61% per source file / −67% in the edge-eval run), suggesting a **possible trade-off in edge-gradient fidelity relative to overall pixel accuracy** — worth reporting as a nuance, not a full trade-off. `INFERRED_WITH_LIMITATION`

### 16.5 Warnings on Statistical Validity / Comparability

- n=19 subjects is a small sample for subject-level generalization claims, even though slice-level n≈125 gives high nominal statistical power. `INFERRED_WITH_LIMITATION`
- No literature-comparison claim should be made without confirming matched dose levels, datasets, and evaluation protocols — the workspace's literature comparisons are qualitative/indirect only. `INFERRED_WITH_LIMITATION`
- The unresolved multiple-CSV ambiguity for Phase 3 (§9.1) must be fixed before quoting any single "final" Phase 3 number. `INFERRED_WITH_LIMITATION`

### 16.6 Defensible Claims vs. Claims to Avoid

| Defensible (supported by evidence) | Avoid (not supported / unverifiable) |
|---|---|
| "Phase 3 significantly improves PSNR/SSIM/RMSE/MAE over Phase 2 on the paired test set (p<0.001, large effect sizes)." | "Our method outperforms published state-of-the-art methods X%~Y%" (literature comparison not protocol-matched) |
| "The improvement is consistent across best-case and challenging-case slices, though one subject shows minimal benefit." | "The Swin Transformer mechanism improves denoising performance over a CNN baseline" (this ablation was never run) |
| "A genuine Sobel-gradient analysis confirms improved edge-magnitude fidelity in Phase 3." | "SSIM > 0.94 in 98% of Phase 3 slices" (verified false; correct figure is 68.8% at 0.94, 96% at 0.90) |
| "The dataset is ADNI PET data with simulated DRF=20 low-dose noise." | "The dataset is confirmed FDG-PET" (tracer is inferred/assumed, not confirmed in metadata) |

---

## 17. Verified Numerical Results Table

| Experiment/Model | Dataset split | N | PSNR | SSIM | RMSE | MAE | Notes | Source | Label |
|---|---|---|---|---|---|---|---|---|---|
| Phase 2 (Swin-UNet, best.pth, ep.72) | test | 126 | 22.7798 ± 2.7973 | 0.8571 ± 0.0286 | 0.074367 ± 0.009384 | 0.043290 ± 0.006128 | Includes 1 background outlier slice | `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/test_results.csv`; `statistical_report.txt` | `VERIFIED_FROM_RESULT_FILE` |
| Phase 3 (Swin-UNet+GAN, exp002_gan_phase3) | test, brain-only | 125 | 30.6288 ± 2.0421 | 0.9406 ± 0.0254 | 0.030317 ± 0.008714 | 0.019215 ± 0.006466 | Recommended authoritative | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv`; `statistical_report.txt` | `VERIFIED_FROM_RESULT_FILE` |
| Phase 3 (Swin-UNet+GAN, exp002_gan_phase3) | test, all slices | 126 | 30.8345 ± 3.0769 | 0.9409 ± 0.0255 | 0.030088 ± 0.009051 | 0.019074 ± 0.006632 | Includes background slice | same file; `statistical_report.txt` | `VERIFIED_FROM_RESULT_FILE` |
| Phase 3 — alternate CSV (unresolved provenance) | test | 126 | 33.54 (calc., min 20.93, max 78.86) | ~0.94 (not fully profiled) | ~0.023 (not fully profiled) | ~0.014 (not fully profiled) | ⚠️ Provenance unconfirmed | `Phase3_DeepLearning/evaluation_results_phase3/test_results.csv` | `CALCULATED_FROM_AVAILABLE_DATA` + `INFERRED_WITH_LIMITATION` |
| Phase 3 — alternate CSV (unresolved, likely broken run) | test | 126 | 17.16 (calc.) | — | — | — | ⚠️ Anomalous — below own recorded base_psnr (~24.8) | `Phase3_DeepLearning/evaluation/test_results.csv` | `CALCULATED_FROM_AVAILABLE_DATA` + `INFERRED_WITH_LIMITATION` |
| Phase 2 (post-hoc edge-eval run, this investigation) | test | 126 | 22.77977 ± 2.79729 | 0.85706 ± 0.02862 | 0.07437 ± 0.00938 | 0.04329 ± 0.00613 | Cross-checks against authoritative Phase 2 file (consistent) | `thesis_analysis_outputs/edge_aware_results/phase2_edge_metrics.csv` | `CALCULATED_FROM_AVAILABLE_DATA` |
| Phase 3 (post-hoc edge-eval run, this investigation) | test | 126 | 33.53588 ± 4.53958 | 0.94417 ± 0.02555 | 0.02248 ± 0.00772 | 0.01435 ± 0.00562 | ⚠️ Does not match authoritative `detailed_results.csv` (30.63/30.83 dB) | `thesis_analysis_outputs/edge_aware_results/phase3_edge_metrics.csv` | `CALCULATED_FROM_AVAILABLE_DATA` |

---

## 18. Figure Inventory

| Figure filename/path | Proposed section | What it demonstrates | Recommended caption | Status | Label |
|---|---|---|---|---|---|
| `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/best_cases.png` | 4-5-1/4-5-3 | Real Phase 3 best-case reconstructions | "Best-case Phase 3 outputs (Input/Denoised/Target)" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/worst_cases.png` | 4-5-3 | Real Phase 3 worst-case reconstructions | "Challenging Phase 3 cases" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/visualizations/best_worst_cases.png` | 4-5-1 | Real Phase 2 best/worst | "Phase 2 baseline reconstructions" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `Phase2_DeepLearning/evaluation/visualizations/comparison_grid.png` | 4-5-1 | Real Phase 2 multi-slice grid | "Phase 2 overview grid" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/evaluation/visualizations/comparison_grid.png` | 4-5-1 | Real Phase 3 multi-slice grid | "Phase 3 overview grid" | Needs revision — verify checkpoint match given §9.1 ambiguity | `VERIFIED_FROM_RESULT_FILE` + `INFERRED_WITH_LIMITATION` |
| `thesis_analysis_outputs/plots/comparison_psnr.png` | 4-4 | PSNR distribution comparison, 300 DPI | "PSNR boxplot + histogram, Phase 2 vs 3" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/comparison_ssim.png` | 4-4 | SSIM distribution comparison, 300 DPI | "SSIM boxplot + histogram, Phase 2 vs 3" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/comparison_rmse.png` | 4-4 | RMSE distribution comparison, 300 DPI | "RMSE boxplot + histogram, Phase 2 vs 3" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/comparison_mae.png` | 4-4 | MAE distribution comparison, 300 DPI | "MAE boxplot + histogram, Phase 2 vs 3" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/plots/combined_metrics_comparison.png` | 4-4 | 2×2 violin plot, all 4 metrics, 300 DPI | "Combined metric comparison" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/evaluation_results_phase3/visualizations/metric_distributions.png` | 4-4/4-5-2 | Phase 3 PSNR/SSIM/RMSE/MAE histograms | "Phase 3 metric distributions" | Ready, but from an unresolved-provenance folder (§9.1) | `VERIFIED_FROM_RESULT_FILE` + `INFERRED_WITH_LIMITATION` |
| `thesis_visual_assets_packaged/fig_4_5_2_9panel_slice034_010_S_4442_best.png` (and 6 similar files) | 4-5-2 | 9-panel comparison, **synthetic data** | N/A — must disclose synthetic nature | **Needs revision — synthetic, not real data** | `VERIFIED_FROM_RESULT_FILE` (synthetic status confirmed) |
| `thesis_visual_assets_packaged/fig_4_5_2_edge_analysis_gradient_proxy.png` | 4-5-2 | Proxy edge metric (RMSE×(1−SSIM)) | N/A | Needs revision — prefer real Sobel results from `edge_aware_results/` | `VERIFIED_FROM_RESULT_FILE` + `INFERRED_WITH_LIMITATION` |
| `thesis_visual_assets_packaged/fig_4_5_2_ssim_threshold_verification.png` | 4-5-2 | SSIM threshold CDF + histogram + correction table | "SSIM threshold verification (corrects 98% claim to 68.8%/96%)" | Ready | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_visual_assets_packaged/fig_4_5_3_best_worst_metrics_summary.png` | 4-5-3 | Top-5 best + bottom-3 challenging slices, PSNR/SSIM | "Best/worst slice metrics summary" | Ready | `VERIFIED_FROM_RESULT_FILE` |

---

## 19. Missing Information Checklist

### 19.1 Dataset (§2.5, §3)
- Train/val exact split row counts (only ratios known: 80/10/10). `NOT_FOUND_IN_WORKSPACE`
- Confirmed tracer (FDG assumed by the exploration notebook itself, not verified in DICOM metadata). `NOT_FOUND_IN_WORKSPACE`
- Scanner manufacturer/model. `NOT_FOUND_IN_WORKSPACE`
- The `NEW-DATA_12_17_2025 (1).csv` manifest file itself. `NOT_FOUND_IN_WORKSPACE`

### 19.2 Hardware/Software (§5)
- Original training-time OS, CPU, RAM. `NOT_FOUND_IN_WORKSPACE`
- `requirements.txt`/environment snapshot from training time. `NOT_FOUND_IN_WORKSPACE`
- Confirmation that current session's GPU/CUDA match the original training run. `NOT_FOUND_IN_WORKSPACE`

### 19.3 Results (§9)
- Definitive script/checkpoint provenance for `evaluation_results_phase3/test_results.csv` (33.54 dB). `NOT_FOUND_IN_WORKSPACE`
- Definitive script/checkpoint provenance for `evaluation/test_results.csv` (17.16 dB, anomalous). `NOT_FOUND_IN_WORKSPACE`
- Exact checkpoint filename used for `exp002_gan_phase3/evaluation_final/detailed_results.csv`. `NOT_FOUND_IN_WORKSPACE`
- Train/val split result files (only test results found). `NOT_FOUND_IN_WORKSPACE`

### 19.4 Stability (§10)
- Subject-wise aggregated statistics (only slice-pooled exist). `NOT_FOUND_IN_WORKSPACE`
- Formal outlier detection methodology (e.g., IQR-based). `NOT_FOUND_IN_WORKSPACE`
- Formal quartile/IQR report (only min/max/mean/std/median calculable). `NOT_FOUND_IN_WORKSPACE`

### 19.5 Ablation (§15)
- Any executed non-Swin baseline results. `NOT_FOUND_IN_WORKSPACE`
- Any single/partial loss-term training runs (Charbonnier-only, Charbonnier+SSIM, L1-only, L1+perceptual). `NOT_FOUND_IN_WORKSPACE`

### 19.6 Visual Results (§12)
- Real (non-synthetic) 9-panel comparison images with true anatomical detail (raw `.npy` slice files not present in workspace). `NOT_FOUND_IN_WORKSPACE`
- Output PNGs from `visualize_comparison()` (4-panel with real difference/residual heatmap). `NOT_FOUND_IN_WORKSPACE`

---

## 20. Source File Inventory

All files directly inspected during this investigation and the prior conversation turns from which this report is compiled:

| File path | Type | Relevant section(s) | Label |
|---|---|---|---|
| `Data/Processed/stage07_dataset_splits/test_split.csv` | CSV | §2.4, §3 | `VERIFIED_FROM_RESULT_FILE` |
| `Phase0_Exploration/00_dataset_exploration.ipynb` | Notebook | §2.5, §3 | `VERIFIED_FROM_CODE` |
| `Phase1_Preprocessing/modules/stage01_dicom_converter.py` | Code | §4.4 | `VERIFIED_FROM_CODE` |
| `Phase1_Preprocessing/modules/stage02_resampling.py` | Code | §4.4 | `VERIFIED_FROM_CODE` |
| `Phase1_Preprocessing/modules/stage03_spatial_normalization.py` | Code | §4.4 | `VERIFIED_FROM_CODE` (name only) |
| `Phase1_Preprocessing/modules/stage04_skull_stripping.py` | Code | §4.4 | `VERIFIED_FROM_CODE` (name only) |
| `Phase1_Preprocessing/modules/stage05_intensity_normalization.py` | Code | §4.4 | `VERIFIED_FROM_CODE` |
| `Phase1_Preprocessing/modules/stage06_noise_simulation.py` | Code | §2.6, §4.4 | `VERIFIED_FROM_CODE` |
| `Phase1_Preprocessing/modules/stage07_data_splitting.py` | Code | §2.4, §3.3 | `VERIFIED_FROM_CODE` |
| `Phase1_Preprocessing/modules/stage08_slice_extraction.py` | Code | §4.4 | `VERIFIED_FROM_CODE` (name only) |
| `Phase1_Preprocessing/modules/stage09_dataloader.py` | Code | §4.4 | `VERIFIED_FROM_CODE` (name only) |
| `Phase1_Preprocessing/config/settings.py` | Code | §2.5 (checked for tracer/scanner, none found) | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml` | Config | §6 | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/config/config_gan.yaml` | Config | §7 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/src/models/swin_unet.py` | Code | §6.2, §15.1 | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/src/models/swin_unet.py` | Code | §6.2 (identical duplicate) | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/src/models/discriminator.py` | Code | §7.3, §7.8 | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/src/models/perceptual_loss.py` | Code | §7.5, §7.6 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/src/training/train.py` | Code | §6.3, §6.4 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/src/training/losses.py` | Code | §6.4 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/src/training/charbonnier_loss.py` | Code | §6.4 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/src/training/metrics.py` | Code | §8 | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/src/training/gan_trainer.py` | Code | §7.4, §7.5, §7.7 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/src/data/dataset.py` | Code | §2.3, §4.1-4.3 | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/src/data/dataset.py` | Code | §2.3, §4.1-4.3 (identical duplicate) | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/final_evaluation.py` | Code | §8 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/src/analysis/final_evaluation.py` | Code | §8, §9.1 | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/src/analysis/final_evaluation.py` | Code | §9.1 (window_size discrepancy noted) | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/src/analysis/baseline_comparison.py` | Code | §11, §15.1 | `VERIFIED_FROM_CODE` (confirmed broken/unexecuted) |
| `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/checkpoints/best.pth` | Checkpoint | §2.1, §9.4 | `VERIFIED_FROM_CODE` |
| `Phase3_DeepLearning/experiments/exp002_gan_refinement/checkpoints/best_gan.pth` | Checkpoint | §2.1, §9.4 | `VERIFIED_FROM_CODE` |
| `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/logs/training_log.csv` | CSV | §6.5 | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/experiments/exp002_gan_refinement/logs/gan_training_log.csv` | CSV | §7.7 | `VERIFIED_FROM_RESULT_FILE` |
| `Phase2_DeepLearning/experiments/exp002_full_run_swin_unet/logs/training_log.csv` | CSV | §6.6, §15.2 | `VERIFIED_FROM_RESULT_FILE` (confirmed empty) |
| `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/test_results.csv` | CSV | §9.1, §9.2, §17 | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv` | CSV | §9.1, §9.2, §17 | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/thesis_table.csv` | CSV | §9.3 | `VERIFIED_FROM_RESULT_FILE` |
| `Phase3_DeepLearning/evaluation_results_phase3/test_results.csv` | CSV | §9.1 (unresolved) | `CALCULATED_FROM_AVAILABLE_DATA` + `INFERRED_WITH_LIMITATION` |
| `Phase3_DeepLearning/evaluation/test_results.csv` | CSV | §9.1 (unresolved, anomalous) | `CALCULATED_FROM_AVAILABLE_DATA` + `INFERRED_WITH_LIMITATION` |
| `thesis_analysis_outputs/statistical_report.txt` | Report | §9.2, §9.3, §10.1, §10.2 | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/literature_comparison.md` | Report | §11.1 | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/section_4_5_outputs/DETAILED_SLICE_RESULTS.csv` | CSV | §14 | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/section_4_5_outputs/EDGE_ANALYSIS_SUMMARY.md` | Report | §13.1, §13.2 | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/section_4_5_outputs/SECTION_4_5_DATA_REPORT.md` | Report | §12, §14.4 | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/section_4_5_outputs/VISUAL_ASSETS_LOG.md` | Report | §12 | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/edge_aware_results/phase2_edge_metrics.csv` | CSV | §9.5, §13.3, §17 | `CALCULATED_FROM_AVAILABLE_DATA` (generated this investigation) |
| `thesis_analysis_outputs/edge_aware_results/phase3_edge_metrics.csv` | CSV | §9.5, §13.3, §17 | `CALCULATED_FROM_AVAILABLE_DATA` (generated this investigation) |
| `thesis_analysis_outputs/edge_aware_results/edge_metrics_summary.txt` | Report | §9.5, §13.3 | `CALCULATED_FROM_AVAILABLE_DATA` (generated this investigation) |
| `thesis_visual_assets_packaged/image_inventory_report.md` | Report | §12.2 | `VERIFIED_FROM_RESULT_FILE` |
| `Codes/edge_aware_eval.py` | Code | §9.5, §13.3 | `VERIFIED_FROM_CODE` (created this investigation) |
| `thesis_analysis_outputs/CHAPTER_4_6_ABLATION_BRIEFING.md` | Report (prior deliverable) | §15 | `VERIFIED_FROM_RESULT_FILE` |
| `thesis_analysis_outputs/CHAPTER_3_SWINPIX_TECHNICAL_SPECIFICATION.md` | Report (prior deliverable) | §6, §7 (architecture cross-reference) | `VERIFIED_FROM_RESULT_FILE` |

**Environment queries performed directly in this session (not files):** `python --version`, `torch.__version__`, `torchvision.__version__`, `torch.version.cuda`, `torch.backends.cudnn.version()`, `torch.cuda.get_device_name(0)`, `torch.cuda.get_device_properties(0).total_memory` — all `CALCULATED_FROM_AVAILABLE_DATA`.

---

*End of report. Compiled entirely from direct source-code, configuration, checkpoint, and result-file inspection plus in-session calculations. No values were invented, estimated, or silently filled in; all gaps are explicitly marked `NOT_FOUND_IN_WORKSPACE` or `INFERRED_WITH_LIMITATION`.*
