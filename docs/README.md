# final_edit — Index

## Purpose

This folder contains the consolidated, evidence-based Chapter 4 report for the SwinPix PET denoising thesis (`CHAPTER_4_COMPLETE_EVIDENCE_REPORT.md`). It compiles **every** finding from a complete workspace investigation covering the project overview, dataset, preprocessing, hardware/software environment, Phase 2 and Phase 3 training configurations, evaluation metrics, quantitative and qualitative results, edge-preservation analysis, best/worst cases, ablation-study evidence, and final discussion support — with every claim traced to an exact source file, and every gap explicitly labeled rather than filled in.

**No original project files or result files were modified.** This folder (`final_edit/`) contains only newly created documentation files.

## Report Generation

- **Date/time of generation:** 2026-08-19
- **Investigation scope:** Full recursive inspection of `D:\Books\Master\Thesis\Codes` (Phase0_Exploration, Phase1_Preprocessing, Phase2_DeepLearning, Phase3_DeepLearning, thesis_analysis_outputs, thesis_visual_assets_packaged), plus direct interrogation of the current Python/PyTorch/CUDA runtime environment.

## Included Sections (in `CHAPTER_4_COMPLETE_EVIDENCE_REPORT.md`)

1. Executive Summary
2. Project and Experiment Overview
3. Dataset and Data Splits
4. Preprocessing and Normalization
5. Hardware and Software Environment
6. Phase 2 Training Configuration
7. Phase 3 Training Configuration
8. Evaluation Metric Definitions
9. Quantitative Test Results
10. Stability and Error Distribution
11. Comparison with Other Methods
12. Qualitative and Visual Results
13. Edge and Detail Preservation
14. Best and Worst Samples
15. Ablation Study Evidence
16. Final Discussion Support
17. Verified Numerical Results Table
18. Figure Inventory
19. Missing Information Checklist
20. Source File Inventory

Every numerical claim and file reference in the report is labeled with one of: `VERIFIED_FROM_CODE`, `VERIFIED_FROM_RESULT_FILE`, `CALCULATED_FROM_AVAILABLE_DATA`, `INFERRED_WITH_LIMITATION`, or `NOT_FOUND_IN_WORKSPACE`.

## Files Inspected (Full List)

### Notebooks
- `Phase0_Exploration/00_dataset_exploration.ipynb`

### Preprocessing code (Phase1_Preprocessing/modules/)
- `stage01_dicom_converter.py`
- `stage02_resampling.py`
- `stage03_spatial_normalization.py`
- `stage04_skull_stripping.py`
- `stage05_intensity_normalization.py`
- `stage06_noise_simulation.py`
- `stage07_data_splitting.py`
- `stage08_slice_extraction.py`
- `stage09_dataloader.py`
- `Phase1_Preprocessing/config/settings.py`

### Phase 2 code
- `Phase2_DeepLearning/config/exp001_baseline_swin_unet.yaml`
- `Phase2_DeepLearning/src/models/swin_unet.py`
- `Phase2_DeepLearning/src/training/train.py`
- `Phase2_DeepLearning/src/training/losses.py`
- `Phase2_DeepLearning/src/training/charbonnier_loss.py`
- `Phase2_DeepLearning/src/training/metrics.py`
- `Phase2_DeepLearning/src/data/dataset.py`
- `Phase2_DeepLearning/src/analysis/final_evaluation.py`

### Phase 3 code
- `Phase3_DeepLearning/config/config_gan.yaml`
- `Phase3_DeepLearning/src/models/swin_unet.py`
- `Phase3_DeepLearning/src/models/discriminator.py`
- `Phase3_DeepLearning/src/models/perceptual_loss.py`
- `Phase3_DeepLearning/src/training/gan_trainer.py`
- `Phase3_DeepLearning/src/data/dataset.py`
- `Phase3_DeepLearning/final_evaluation.py`
- `Phase3_DeepLearning/src/analysis/final_evaluation.py`
- `Phase3_DeepLearning/src/analysis/baseline_comparison.py`

### Checkpoints
- `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/checkpoints/best.pth` (and `latest.pth`)
- `Phase3_DeepLearning/experiments/exp002_gan_refinement/checkpoints/best_gan.pth` (and `latest_gan.pth`)

### Logs / Results (CSV)
- `Data/Processed/stage07_dataset_splits/test_split.csv`
- `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/logs/training_log.csv`
- `Phase2_DeepLearning/experiments/exp002_full_run_swin_unet/logs/training_log.csv` (found empty)
- `Phase3_DeepLearning/experiments/exp002_gan_refinement/logs/gan_training_log.csv`
- `Phase2_DeepLearning/experiments/exp001_baseline_swin_unet/final_results_epoch72/test_results.csv`
- `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv`
- `Phase3_DeepLearning/experiments/exp002_gan_phase3/evaluation_final/thesis_table.csv`
- `Phase3_DeepLearning/evaluation_results_phase3/test_results.csv` (provenance unresolved)
- `Phase3_DeepLearning/evaluation/test_results.csv` (provenance unresolved, anomalous)
- `thesis_analysis_outputs/section_4_5_outputs/DETAILED_SLICE_RESULTS.csv`
- `thesis_analysis_outputs/edge_aware_results/phase2_edge_metrics.csv` (generated during investigation)
- `thesis_analysis_outputs/edge_aware_results/phase3_edge_metrics.csv` (generated during investigation)

### Reports / Documentation
- `thesis_analysis_outputs/statistical_report.txt`
- `thesis_analysis_outputs/literature_comparison.md`
- `thesis_analysis_outputs/section_4_5_outputs/EDGE_ANALYSIS_SUMMARY.md`
- `thesis_analysis_outputs/section_4_5_outputs/SECTION_4_5_DATA_REPORT.md`
- `thesis_analysis_outputs/section_4_5_outputs/VISUAL_ASSETS_LOG.md`
- `thesis_analysis_outputs/edge_aware_results/edge_metrics_summary.txt`
- `thesis_visual_assets_packaged/image_inventory_report.md`
- `thesis_analysis_outputs/CHAPTER_4_6_ABLATION_BRIEFING.md`
- `thesis_analysis_outputs/CHAPTER_3_SWINPIX_TECHNICAL_SPECIFICATION.md`

### Runtime environment queries (not files)
- `python --version`, `torch.__version__`, `torchvision.__version__`, `torch.version.cuda`, `torch.backends.cudnn.version()`, `torch.cuda.get_device_name(0)`, `torch.cuda.get_device_properties(0).total_memory`

## Major Limitations of the Investigation

1. **Unresolved result-file ambiguity:** four Phase-3-related result CSVs exist with materially different PSNR values (22.78, 30.63–30.83, 33.54, 17.16 dB); the exact script/checkpoint that produced two of them (`evaluation_results_phase3/test_results.csv` and `evaluation/test_results.csv`) could not be determined from the workspace.
2. **No environment/training-time hardware log exists** — the hardware/software specifications in the report reflect only the current inspection session, not necessarily the original training run.
3. **No genuine ablation experiments exist** for the Swin Transformer mechanism (the only non-Swin baseline script is broken and unexecuted) or for isolated/partial loss-term combinations (only the full Phase 2 and full Phase 3 endpoints exist).
4. **Several qualitative figures are synthetic**, not real image reconstructions (explicitly disclosed in `thesis_visual_assets_packaged/image_inventory_report.md`).
5. **No subject-wise statistical aggregation exists** — all reported statistics are slice-pooled across 19 subjects with unequal slice counts.
6. **Dataset identity (ADNI, tracer=FDG) is only established in an exploratory notebook**, not confirmed by any metadata check in the production Phase1-3 pipeline; the tracer is explicitly an assumption in the notebook's own logic.

For full detail and exact citations for every point above, see `CHAPTER_4_COMPLETE_EVIDENCE_REPORT.md`.
