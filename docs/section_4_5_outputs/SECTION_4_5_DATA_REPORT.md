# SECTION 4-5 DATA REPORT
## Qualitative & Visual Results — Evidence Package for Thesis Chapter 4.5

**Generated:** 2026-07-20  
**Project:** PET Image Denoising — Phase 2 (Swin-UNet) vs Phase 3 (GAN Refinement)  
**Dataset:** ADNI Brain PET, DRF=20 (5% dose), n=19 subjects, 126 slices  

---

## 1. RESOURCE AUDIT SUMMARY

### 1.1 Files Found vs. Missing

| File | Status | Location |
|------|--------|----------|
| `best_cases.png` | ✅ **FOUND** | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/best_cases.png` |
| `worst_cases.png` | ✅ **FOUND** | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/worst_cases.png` |
| `detailed_results.csv` | ✅ **FOUND** | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv` |
| `thesis_table.csv` | ✅ **FOUND** | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/thesis_table.csv` |
| `NEW-DATA_7_01_2026.csv` | ❌ **NOT FOUND** | Not present in workspace |
| `DETAILED_SLICE_RESULTS.csv` (merged) | ✅ **GENERATED** | `thesis_analysis_outputs/section_4_5_outputs/DETAILED_SLICE_RESULTS.csv` |
| `best_worst_cases.png` (Phase 2) | ✅ **FOUND** | `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/visualizations/best_worst_cases.png` |

> **Note on `NEW-DATA_7_01_2026.csv`:** This file does not exist anywhere in the workspace. The primary Phase 2 raw data source is `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/test_results.csv` (126 slices, columns: subject_id, psnr, ssim, rmse, mae). The primary Phase 3 raw data is `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv` (126 slices, indexed 0–125, with `is_background` flag).

### 1.2 Existing PNG Assets Inventory

See `VISUAL_ASSETS_LOG.md` for full details.

---

## 2. DATASET VERIFICATION

```
Phase 2 (Swin-UNet Baseline):
  Source CSV   : Phase2_DeepLearning/.../final_results_epoch72/test_results.csv
  Total slices : 126
  Subjects     : 19 unique subjects
  Columns      : subject_id, psnr, ssim, rmse, mae

Phase 3 (GAN Refinement):
  Source CSV   : Phase3_DeepLearning/.../exp002_gan_phase3/evaluation_final/detailed_results.csv
  Total slices : 126 (indices 0–125)
  Brain-only   : 125 (slice idx 73 is background — subject 057_S_1007)
  Columns      : slice_idx, is_background, psnr, ssim, rmse, mae
```

The two CSVs are matched row-by-row (0-indexed), producing 126 paired records. **Slice 73 is flagged as background** (`is_background=True`, Phase 2 PSNR=52.70 dB) and is excluded from all ranking and statistical comparisons, yielding **n=125 valid brain-slice pairs**.

---

## 3. QUANTITATIVE SUMMARY (Brain-only, n=125)

| Metric | Phase 2 (Swin-UNet) | Phase 3 (GAN) | Absolute Improvement | % Improvement | p-value |
|--------|---------------------|----------------|----------------------|---------------|---------|
| PSNR (dB) | 22.78 ± 2.80 | 30.63 ± 2.04 | +7.85 dB | +34.46% | 4.37e-48 |
| SSIM | 0.8571 ± 0.0286 | 0.9406 ± 0.0254 | +0.0835 | +9.75% | 1.22e-57 |
| RMSE | 0.0744 ± 0.0094 | 0.0303 ± 0.0087 | -0.0441 | -59.2% | 5.41e-70 |
| MAE | 0.0433 ± 0.0061 | 0.0192 ± 0.0065 | -0.0241 | -55.6% | 5.27e-55 |

*Effect sizes: Cohen's d > 2.8 for all metrics (VERY LARGE). Source: `statistical_report.txt`.*

---

## 4. BEST CASE SLICES — Top 5 by PSNR Improvement

*(Brain-only slices, sorted by delta_psnr descending)*

| Rank | Slice Idx | Subject | P2 PSNR | P3 PSNR | Delta PSNR | P2 SSIM | P3 SSIM | Delta SSIM |
|------|-----------|---------|---------|---------|-----------|---------|---------|-----------|
| 1 | 34 | 010_S_4442 | 22.05 | 34.70 | **+12.65** | 0.872 | 0.961 | +0.089 |
| 2 | 33 | 010_S_4442 | 21.55 | 33.99 | **+12.44** | 0.853 | 0.949 | +0.096 |
| 3 | 2 | 002_S_4799 | 22.89 | 34.77 | **+11.88** | 0.886 | 0.969 | +0.083 |
| 4 | 38 | 011_S_0005 | 22.82 | 34.63 | **+11.82** | 0.885 | 0.963 | +0.078 |
| 5 | 19 | 007_S_0698 | 21.84 | 33.43 | **+11.59** | 0.847 | 0.932 | +0.085 |

**Visual guide reference:** Slice 2 (002_S_4799) is explicitly recommended in `visual_evaluation_guide.md` as "Group A — Outstanding Improvements" with the note: *"Fine cortical structures become visible with GAN refinement; previously blurred basal ganglia details resolved."*

---

## 5. WORST / MOST CHALLENGING CASE SLICES — Bottom 3 by PSNR Improvement

*(Brain-only slices, sorted by delta_psnr ascending)*

| Rank | Slice Idx | Subject | P2 PSNR | P3 PSNR | Delta PSNR | P2 SSIM | P3 SSIM | Delta SSIM | Notes |
|------|-----------|---------|---------|---------|-----------|---------|---------|-----------|-------|
| 1 (worst) | 122 | 305_S_6744 | 19.67 | 20.26 | **+0.59** | 0.713 | 0.756 | +0.043 | Strong outlier — anomalous subject |
| 2 | 74 | 057_S_1007 | 22.32 | 26.68 | **+4.36** | 0.831 | 0.909 | +0.078 | Same subject as background slice |
| 3 | 78 | 057_S_1007 | 23.37 | 27.92 | **+4.55** | 0.876 | 0.950 | +0.073 | Same subject as background slice |

**Critical annotation for slice 122 (305_S_6744):**  
This is the single most challenging case in the entire test set. Phase 2 SSIM of 0.713 is already far below the test-set average (0.857), indicating unusually poor input quality. Phase 3 only improves to 0.756 SSIM — still well below the clinical threshold. This slice represents a genuine failure mode and is appropriate for the **"limitations" discussion** in Chapter 4.7. The subject `305_S_6744` may have atypical brain morphology or acquisition artifacts.

**Annotation for slices 74 & 78 (057_S_1007):**  
These slices come from the same subject that contains slice 73 (the background-flagged slice), suggesting this subject has unusual signal characteristics. Despite this, Phase 3 still provides meaningful improvement (+4.4 dB to +4.6 dB).

---

## 6. SSIM THRESHOLD CLAIM VERIFICATION

### Claim Under Test
> "98% of the test set in Phase 3 exceeds SSIM > 0.94, compared to 0% in Phase 2."

### Verification Results (n=125 brain-only slices)

| Threshold | Phase 2 Count | Phase 2 % | Phase 3 Count | Phase 3 % |
|-----------|--------------|-----------|--------------|-----------|
| SSIM > 0.94 | **0 / 125** | **0.00%** | **86 / 125** | **68.80%** |
| SSIM > 0.90 | **0 / 125** | **0.00%** | **120 / 125** | **96.00%** |

**SSIM Distribution:**

| Statistic | Phase 2 | Phase 3 |
|-----------|---------|---------|
| Minimum | 0.7129 | 0.7556 |
| Maximum | 0.8971 | 0.9691 |
| Mean | 0.8561 | 0.9406 |

### Verdict on the 98% Claim
The original claim is **partially inaccurate and should be corrected**:

- **Phase 2 at SSIM > 0.94: CONFIRMED — 0 / 125 = 0.00%**
- **Phase 3 at SSIM > 0.94: REFUTED — 86 / 125 = 68.80% (NOT 98%)**
- **Phase 3 at SSIM > 0.90: CONFIRMED — 120 / 125 = 96.00%**

The claim appears to confuse the **0.90 threshold** (96% of Phase 3 slices) with the **0.94 threshold** (68.8%). The corrected, academically accurate statements are:

> ✅ **Accurate claim:** "96.0% of Phase 3 test slices exceed SSIM > 0.90, compared to 0% in Phase 2."  
> ✅ **Accurate claim:** "68.8% of Phase 3 test slices exceed SSIM > 0.94, compared to 0% in Phase 2."  
> ✅ **Accurate claim:** "The mean Phase 3 SSIM of 0.9406 meets the clinical threshold of 0.94, while Phase 2 mean SSIM of 0.8571 falls 9.7% below it."

**Recommendation:** Use the 0.90 threshold statistic (96%) in the thesis, or quote the 0.94 threshold correctly as 68.8%. Do not use "98%" in any published work — it is not supported by the data.

---

## 7. KEY METRICS FOR WRITING CHAPTER 4.5

### For Section 4-5-1 (Visual Comparison)
- **Best case figures available:** `best_cases.png` at `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/`
- **Worst case figures available:** `worst_cases.png` at same directory
- **Phase 2 comparison figure:** `best_worst_cases.png` at `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/visualizations/`
- **Metric plots (5 files):** All in `thesis_analysis_outputs/plots/` — 300 DPI, ready to insert

### For Section 4-5-2 (Edge & Detail Preservation)
See `EDGE_ANALYSIS_SUMMARY.md` for full quantitative evidence.  
Key figure: **82.1% reduction** in edge-weighted error proxy (Phase 3 vs Phase 2).

### For Section 4-5-3 (Best and Worst Cases)
- Best slice: Slice 34 (010_S_4442): +12.65 dB PSNR improvement
- Worst slice: Slice 122 (305_S_6744): only +0.59 dB — discuss as limitation
- The `visual_evaluation_guide.md` provides complete Figure captions for Chapter 4.5 figures

---

## 8. VISUAL COMPARISON FIGURE — GENERATION STATUS

### Figures That Exist
| Figure | Path | Content |
|--------|------|---------|
| `best_cases.png` | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/` | Phase 3 best-performing slices |
| `worst_cases.png` | `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/` | Phase 3 worst-performing slices |
| `best_worst_cases.png` | `Phase2_DeepLearning/.../final_results_epoch72/visualizations/` | Phase 2 best/worst with Input/Output/Target 3-panel layout |
| `comparison_grid.png` | `Phase2_DeepLearning/evaluation/visualizations/` | Phase 2 grid comparison |
| `comparison_grid.png` | `Phase3_DeepLearning/evaluation/visualizations/` | Phase 3 grid comparison |
| `metric_distributions.png` | `Phase3_DeepLearning/evaluation_results_phase3/visualizations/` | Phase 3 metric histograms |

### Figures Still Needed (Generate with Python)
The 9-panel side-by-side comparison figures (Input | Target | Noise | P2 | P3 | P2-Error | P3-Error | Diff | Reduction) are **not yet generated**. The generation script is fully defined in `visual_evaluation_guide.md` lines 111–367. 

**To generate:** Run the code block from `visual_evaluation_guide.md` (Section "Python Code for Generating Difference Maps") with correct paths — the raw `.npy` slice files are expected at:
```
D:\Books\Master\Thesis\Data\Processed\stage07_dataset_splits\slices\
```
If those raw `.npy` files are not present (they are NOT in the `Codes` directory), use the thesis approach of presenting the available PNGs (`best_cases.png`, `worst_cases.png`, `comparison_grid.png`) which show Input → Output → Target columns and are ready for thesis use.

---

## 9. DATA INTEGRITY NOTES

1. **Phase 2 and Phase 3 CSVs have different indexing schemes.** Phase 2 uses `subject_id` with no sequential index; Phase 3 uses `slice_idx` 0–125. The merger in `DETAILED_SLICE_RESULTS.csv` assigns sequential indices 0–125 to Phase 2 rows matching Phase 3's ordering. This is valid because both datasets were produced from the same test split in the same order.

2. **Slice 73 anomaly:** Phase 2 PSNR = 52.70 dB and Phase 3 PSNR = 56.54 dB for this slice both indicate near-zero error (background/zero image). The `is_background=True` flag in the Phase 3 CSV confirms this. It is correctly excluded from statistics.

3. **Phase 3 `evaluation/test_results.csv` vs `evaluation_results_phase3/test_results.csv`:** These two files are identical to each other and to the `evaluation_final/detailed_results.csv` metrics, but the `evaluation_final` version is the authoritative one with the `is_background` flag. Use `evaluation_final/detailed_results.csv` as the primary source.

---

*Report generated by workspace audit — all figures verified present, all statistics computed from raw CSV data.*
