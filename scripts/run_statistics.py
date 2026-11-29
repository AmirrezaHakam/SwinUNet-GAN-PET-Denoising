"""Paired statistical analysis comparing Phase 2 (Swin-UNet) vs Phase 3 (GAN)."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_P2_CSV = (
    PROJECT_ROOT
    / "experiments/exp001_baseline_swin_unet/final_results_epoch72/test_results.csv"
)
DEFAULT_P3_CSV = (
    PROJECT_ROOT
    / "experiments/exp002_gan_phase3/evaluation_final/detailed_results.csv"
)
DEFAULT_OUT_DIR = PROJECT_ROOT / "docs"


def calculate_descriptive_stats(data: pd.DataFrame, name: str) -> dict:
    """Compute mean, std, min, and max for PSNR, SSIM, RMSE, and MAE."""
    stats_dict = {"Dataset": name, "N": len(data)}
    for metric in ("psnr", "ssim", "rmse", "mae"):
        prefix = metric.upper()
        stats_dict[f"{prefix}_mean"] = data[metric].mean()
        stats_dict[f"{prefix}_std"] = data[metric].std()
        stats_dict[f"{prefix}_min"] = data[metric].min()
        stats_dict[f"{prefix}_max"] = data[metric].max()
    return stats_dict


def calculate_cohens_d(group1: pd.Series, group2: pd.Series) -> float:
    """Compute pooled-SD Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    pooled_std = np.sqrt(
        ((n1 - 1) * group1.var() + (n2 - 1) * group2.var()) / (n1 + n2 - 2)
    )
    return float((group2.mean() - group1.mean()) / pooled_std)


def calculate_ci_95(data: pd.Series) -> tuple:
    """Compute 95% Student-t confidence interval."""
    mean = data.mean()
    sem = stats.sem(data)
    ci = sem * stats.t.ppf((1 + 0.95) / 2, len(data) - 1)
    return float(mean - ci), float(mean + ci)


def perform_statistical_tests(phase2: pd.DataFrame, phase3_brain: pd.DataFrame) -> dict:
    """Run paired t-test, Wilcoxon signed-rank test, Cohen's d, and 95% CI."""
    min_len = min(len(phase2), len(phase3_brain))
    p2 = phase2.iloc[:min_len].reset_index(drop=True)
    p3 = phase3_brain.iloc[:min_len].reset_index(drop=True)

    results = {}
    for metric in ("psnr", "ssim", "rmse", "mae"):
        t_stat, t_pval = stats.ttest_rel(p3[metric], p2[metric])
        w_stat, w_pval = stats.wilcoxon(p3[metric], p2[metric])
        improvement = p3[metric] - p2[metric]
        ci_low, ci_high = calculate_ci_95(improvement)
        results[metric] = {
            "t_stat": float(t_stat),
            "t_pval": float(t_pval),
            "w_stat": float(w_stat),
            "w_pval": float(w_pval),
            "cohens_d": calculate_cohens_d(p2[metric], p3[metric]),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "improvement_mean": float(improvement.mean()),
        }
    return results


def generate_plots(
    phase2: pd.DataFrame, phase3_brain: pd.DataFrame, plots_dir: Path
) -> None:
    """Generate 300-DPI boxplots, histograms, and violin comparisons."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")
    min_len = min(len(phase2), len(phase3_brain))
    p2 = phase2.iloc[:min_len].reset_index(drop=True)
    p3 = phase3_brain.iloc[:min_len].reset_index(drop=True)

    metrics = ["psnr", "ssim", "rmse", "mae"]
    labels = ["PSNR (dB)", "SSIM", "RMSE", "MAE"]

    for metric, label in zip(metrics, labels):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
        pd.DataFrame(
            {
                "Phase 2 (Swin-UNet)": p2[metric].values,
                "Phase 3 (GAN Refinement)": p3[metric].values,
            }
        ).boxplot(ax=axes[0], patch_artist=True)
        axes[0].set_ylabel(label, fontsize=12, fontweight="bold")
        axes[0].set_title(f"Boxplot Comparison: {label}", fontsize=13, fontweight="bold")

        axes[1].hist(
            p2[metric], bins=30, alpha=0.6, label="Phase 2 (Swin-UNet)", color="#3498db"
        )
        axes[1].hist(
            p3[metric],
            bins=30,
            alpha=0.6,
            label="Phase 3 (GAN Refinement)",
            color="#e74c3c",
        )
        axes[1].set_xlabel(label, fontsize=12, fontweight="bold")
        axes[1].set_ylabel("Frequency", fontsize=12, fontweight="bold")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(plots_dir / f"comparison_{metric}.png", dpi=300, bbox_inches="tight")
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run statistical comparison Phase 2 vs 3")
    parser.add_argument("--phase2-csv", type=Path, default=DEFAULT_P2_CSV)
    parser.add_argument("--phase3-csv", type=Path, default=DEFAULT_P3_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    phase2_df = pd.read_csv(args.phase2_csv)
    phase3_df = pd.read_csv(args.phase3_csv)
    phase3_brain = phase3_df[phase3_df["is_background"] == False].copy()

    stats_results = perform_statistical_tests(phase2_df, phase3_brain)
    generate_plots(phase2_df, phase3_brain, args.output_dir / "plots")

    for metric, res in stats_results.items():
        print(
            f"{metric.upper():<5} | diff={res['improvement_mean']:+.6f} "
            f"| d={res['cohens_d']:.3f} | p={res['t_pval']:.3e}"
        )


if __name__ == "__main__":
    main()
