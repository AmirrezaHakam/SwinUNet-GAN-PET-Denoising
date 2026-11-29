import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import zoom


def compare_stages(path_a, path_b, title_a, title_b, subject_id, check_type="visual"):
    """
    Compares two NIfTI files to validate transformation quality.
    NOW SUPPORTS DIFFERENT SHAPES - automatically resamples for visualization.

    Args:
        path_a (str/Path): Path to the first image (Source/Pre-process).
        path_b (str/Path): Path to the second image (Target/Post-process).
        title_a (str): Display title for first image.
        title_b (str): Display title for second image.
        subject_id (str): Subject identifier for the plot title.
        check_type (str): 'visual' for overlay, 'hist' for histogram comparison.
    """
    try:
        # Load and force canonical orientation (Standardizes axes to RAS)
        img_a = nib.as_closest_canonical(nib.load(str(path_a)))
        img_b = nib.as_closest_canonical(nib.load(str(path_b)))

        data_a = img_a.get_fdata()
        data_b = img_b.get_fdata()

        original_shape_a = data_a.shape
        original_shape_b = data_b.shape

        # NEW: Handle shape mismatch by resampling A to match B's shape
        if data_a.shape != data_b.shape:
            print(f"ℹ️  Shape difference detected for {subject_id}:")
            print(f"   {title_a}: {data_a.shape}")
            print(f"   {title_b}: {data_b.shape}")
            print(f"   → Resampling {title_a} to {title_b} space for visualization...")

            # Calculate zoom factors
            zoom_factors = np.array(data_b.shape) / np.array(data_a.shape)

            # Resample data_a to match data_b's shape
            data_a_resampled = zoom(
                data_a, zoom_factors, order=1, mode="constant", cval=0
            )

            print(f"   ✅ Resampled to: {data_a_resampled.shape}")

            # Use resampled version for comparison
            data_a = data_a_resampled

        # Find a middle slice that actually contains brain data (from target image)
        valid_slices = np.where(data_b.sum(axis=(0, 1)) > 0)[0]
        if len(valid_slices) > 0:
            mid_z = valid_slices[len(valid_slices) // 2]
        else:
            mid_z = data_b.shape[2] // 2

        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        plt.suptitle(
            f"Subject: {subject_id} | {title_a} ➡️ {title_b}",
            fontsize=14,
            fontweight="bold",
        )

        # Plot A (Original - possibly resampled for display)
        disp_a = np.rot90(data_a[:, :, mid_z])
        ax[0].imshow(disp_a, cmap="gray")
        ax[0].set_title(
            f"{title_a}\n"
            f"Original: {original_shape_a}\n"
            f"Display: {data_a.shape}\n"
            f"Max: {data_a.max():.1f}"
        )
        ax[0].axis("off")

        # Plot B (Processed)
        disp_b = np.rot90(data_b[:, :, mid_z])
        ax[1].imshow(disp_b, cmap="gray")
        ax[1].set_title(
            f"{title_b}\n" f"Shape: {data_b.shape}\n" f"Max: {data_b.max():.1f}"
        )
        ax[1].axis("off")

        # Plot C (Comparison Logic)
        if check_type == "hist":
            # Histogram Density Plot
            sns.kdeplot(
                data_a[data_a > 0].flatten(),
                ax=ax[2],
                color="red",
                label=f"{title_a} (original: {original_shape_a})",
                fill=True,
                alpha=0.3,
            )
            sns.kdeplot(
                data_b[data_b > 0].flatten(),
                ax=ax[2],
                color="green",
                label=f"{title_b} ({original_shape_b})",
                fill=True,
                alpha=0.3,
            )
            ax[2].set_title("Intensity Histogram Comparison")
            ax[2].legend()
            ax[2].set_xlim(left=0)

        elif check_type == "visual":
            # RGB Overlay: Red channel = Input, Green channel = Output
            # Normalize for display
            a_norm = disp_a / (disp_a.max() + 1e-8)
            b_norm = disp_b / (disp_b.max() + 1e-8)

            rgb = np.zeros((*a_norm.shape, 3))
            rgb[..., 0] = a_norm  # Red (Before)
            rgb[..., 1] = b_norm  # Green (After)

            ax[2].imshow(rgb)
            ax[2].set_title(
                "Overlay Check\n"
                f"(Red={title_a}, Green={title_b})\n"
                "Yellow=Good overlap"
            )
            ax[2].axis("off")

        plt.tight_layout()
        plt.show()

        print(f"✅ Visualization complete for {subject_id}")
        print()
        return True

    except Exception as e:
        print(f"❌ Error comparing {subject_id}: {e}")
        import traceback

        traceback.print_exc()
        return False
