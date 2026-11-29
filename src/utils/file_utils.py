"""
File system utilities for finding and managing DICOM/NIfTI files.
"""

from pathlib import Path
from typing import List, Optional
import logging

logger = logging.getLogger("Phase1_Pipeline")


def find_dicom_series(base_path: Path, subject_id: str) -> Optional[Path]:
    """
    Find DICOM directory for a given subject.

    Parameters
    ----------
    base_path : Path
        Base data directory
    subject_id : str
        Subject identifier (e.g., '002_S_0413')

    Returns
    -------
    Path or None
        Path to DICOM directory if found, None otherwise
    """
    possible_paths = [
        base_path / subject_id,
        base_path / subject_id.split("_")[0] / subject_id,
    ]

    for path in possible_paths:
        if path.exists() and path.is_dir():
            # Verify it contains DICOM files
            dicom_files = list(path.rglob("*.dcm"))
            if dicom_files:
                logger.debug(f"Found {len(dicom_files)} DICOM files in {path}")
                return path

    logger.warning(f"No DICOM directory found for subject: {subject_id}")
    return None


def get_dicom_files(dicom_dir: Path) -> List[Path]:
    """
    Get sorted list of DICOM files from directory.

    Parameters
    ----------
    dicom_dir : Path
        Directory containing DICOM files

    Returns
    -------
    List[Path]
        Sorted list of DICOM file paths
    """
    dicom_files = sorted(list(dicom_dir.rglob("*.dcm")))

    if not dicom_files:
        raise FileNotFoundError(f"No DICOM files found in {dicom_dir}")

    return dicom_files


def safe_save_nifti(image, output_path: Path, compress: bool = True) -> bool:
    """
    Safely save SimpleITK image as NIfTI.

    Parameters
    ----------
    image : sitk.Image
        SimpleITK image object
    output_path : Path
        Output file path
    compress : bool
        Use compression (.nii.gz)

    Returns
    -------
    bool
        True if successful, False otherwise
    """
    import SimpleITK as sitk

    try:
        # Ensure parent directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Add .gz extension if compression requested
        if compress and not str(output_path).endswith(".gz"):
            output_path = Path(str(output_path) + ".gz")

        sitk.WriteImage(image, str(output_path), useCompression=compress)
        logger.debug(f"Saved: {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to save {output_path}: {e}")
        return False


def validate_nifti(nifti_path: Path) -> bool:
    """
    Validate NIfTI file integrity.

    Parameters
    ----------
    nifti_path : Path
        Path to NIfTI file

    Returns
    -------
    bool
        True if valid, False otherwise
    """
    import SimpleITK as sitk

    try:
        if not nifti_path.exists():
            return False

        # Try to load image
        image = sitk.ReadImage(str(nifti_path))

        # Check basic properties
        size = image.GetSize()
        if any(dim <= 0 for dim in size):
            logger.error(f"Invalid dimensions: {size}")
            return False

        return True

    except Exception as e:
        logger.error(f"Validation failed for {nifti_path}: {e}")
        return False
