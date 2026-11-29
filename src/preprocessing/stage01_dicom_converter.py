# modules/dicom_converter.py

"""
DICOM to NIfTI Converter Module
Handles robust series detection and conversion using SimpleITK.
Supports recursive directory search for nested DICOM structures (e.g., ADNI).
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional
import SimpleITK as sitk
import json
from datetime import datetime


class DicomConverter:
    """
    Robust DICOM to NIfTI converter with multi-series support.
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize DICOM Converter.

        Args:
            logger: Logger instance (creates default if None)
        """
        self.logger = logger or self._setup_default_logger()

    def _setup_default_logger(self) -> logging.Logger:
        """Create default logger."""
        logger = logging.getLogger("DicomConverter")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def find_dicom_series_recursive(
        self, root_dir: Path, max_depth: int = 5
    ) -> List[Dict]:
        """
        Recursively find all DICOM series in directory tree.

        Args:
            root_dir: Root directory to search
            max_depth: Maximum directory depth

        Returns:
            List of series information dictionaries
        """
        all_series = []
        search_count = 0
        max_searches = 1000  # Safety limit

        self.logger.info(f"🔍 Searching recursively in: {root_dir}")

        for subdir in root_dir.rglob("*"):
            if search_count >= max_searches:
                self.logger.warning(f"⚠️  Reached search limit ({max_searches})")
                break

            if not subdir.is_dir():
                continue

            # Check depth
            try:
                depth = len(subdir.relative_to(root_dir).parts)
                if depth > max_depth:
                    continue
            except ValueError:
                continue

            search_count += 1

            try:
                reader = sitk.ImageSeriesReader()
                series_ids = reader.GetGDCMSeriesIDs(str(subdir))

                if series_ids:
                    relative_path = subdir.relative_to(root_dir)

                    for series_id in series_ids:
                        dicom_files = reader.GetGDCMSeriesFileNames(
                            str(subdir), series_id
                        )

                        if dicom_files:
                            series_desc = self._extract_series_description(
                                dicom_files[0]
                            )

                            all_series.append(
                                {
                                    "series_uid": series_id,
                                    "dicom_dir": subdir,
                                    "file_count": len(dicom_files),
                                    "series_description": series_desc,
                                    "relative_path": str(relative_path),
                                }
                            )

            except Exception as e:
                self.logger.debug(f"Skipped {subdir}: {e}")
                continue

        self.logger.info(
            f"✅ Found {len(all_series)} series in {search_count} directories"
        )

        return all_series

    def _extract_series_description(self, dicom_file: str) -> str:
        """Extract series description from DICOM file."""
        try:
            import pydicom

            dcm = pydicom.dcmread(dicom_file, stop_before_pixels=True)
            return str(getattr(dcm, "SeriesDescription", "Unknown"))
        except Exception:
            return "Unknown"

    def get_series_metadata(self, dicom_dir: Path, series_id: str) -> Dict:
        """
        Extract metadata for a DICOM series.

        Args:
            dicom_dir: Directory containing DICOM files
            series_id: Series ID

        Returns:
            Metadata dictionary
        """
        metadata = {
            "series_id": series_id,
            "series_description": "Unknown",
            "modality": "Unknown",
            "manufacturer": "Unknown",
            "num_slices": 0,
        }

        try:
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_id)

            if not dicom_names:
                return metadata

            metadata["num_slices"] = len(dicom_names)

            # Read first file
            reader.SetFileNames([dicom_names[0]])
            reader.MetaDataDictionaryArrayUpdateOn()
            reader.LoadPrivateTagsOn()
            image = reader.Execute()

            # Extract metadata
            keys_to_extract = {
                "0008|103e": "series_description",
                "0008|0060": "modality",
                "0008|0070": "manufacturer",
            }

            for key, name in keys_to_extract.items():
                if image.HasMetaDataKey(key):
                    metadata[name] = image.GetMetaData(key).strip()

        except Exception as e:
            self.logger.warning(f"Could not extract metadata: {e}")

        return metadata

    def convert_series_to_nifti(
        self, dicom_dir: Path, series_id: str, output_path: Path, compress: bool = True
    ) -> bool:
        """
        Convert a DICOM series to NIfTI format.

        Args:
            dicom_dir: Directory containing DICOM files
            series_id: Series ID to convert
            output_path: Output NIfTI file path
            compress: Whether to compress output

        Returns:
            True if successful
        """
        try:
            reader = sitk.ImageSeriesReader()
            dicom_names = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_id)

            if not dicom_names:
                self.logger.error(f"No DICOM files for series {series_id}")
                return False

            self.logger.info(
                f"Converting series {series_id} ({len(dicom_names)} slices)"
            )

            reader.SetFileNames(dicom_names)
            reader.MetaDataDictionaryArrayUpdateOn()
            reader.LoadPrivateTagsOn()

            image = reader.Execute()

            output_path.parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(image, str(output_path), useCompression=compress)

            if not output_path.exists():
                self.logger.error(f"Output file not created: {output_path}")
                return False

            file_size_mb = output_path.stat().st_size / (1024**2)
            self.logger.info(f"✓ Converted: {output_path.name} ({file_size_mb:.2f} MB)")

            return True

        except Exception as e:
            self.logger.error(f"Error converting series {series_id}: {e}")
            return False

    def generate_unique_filename(
        self,
        base_name: str,
        series_index: int,
        series_description: str,
        relative_path: str = "",
        compress: bool = True,
    ) -> str:
        """
        Generate unique filename for multi-series output.

        Args:
            base_name: Subject ID
            series_index: Series number (1-indexed)
            series_description: Series description from DICOM
            relative_path: Relative path for session info
            compress: Whether to use .nii.gz extension

        Returns:
            Generated filename
        """
        # Clean description
        clean_desc = "".join(
            c if c.isalnum() or c in ("-", "_") else "_" for c in series_description
        )
        clean_desc = clean_desc[:30]

        # Extract session date from path
        session_info = ""
        if relative_path:
            parts = Path(relative_path).parts
            for part in parts:
                if "_" in part and any(char.isdigit() for char in part):
                    date_part = part.split("_")[0]
                    if date_part:
                        session_info = f"_{date_part}"
                        break

        extension = ".nii.gz" if compress else ".nii"

        # Single series - simple name
        if series_index == 1:
            return f"{base_name}{session_info}{extension}"

        # Multiple series - add series info
        return f"{base_name}{session_info}_series{series_index:02d}_{clean_desc}{extension}"

    def convert_directory(
        self,
        dicom_dir: Path,
        output_dir: Path,
        subject_id: str,
        compress: bool = True,
        save_metadata: bool = True,
        recursive: bool = True,
    ) -> List[Path]:
        """
        Convert all DICOM series in a directory to NIfTI.

        Args:
            dicom_dir: Directory containing DICOM files
            output_dir: Output directory
            subject_id: Subject identifier
            compress: Compress output files
            save_metadata: Save series metadata JSON
            recursive: Search subdirectories recursively

        Returns:
            List of successfully created NIfTI paths
        """
        output_paths = []

        try:
            # Find series
            if recursive:
                series_found = self.find_dicom_series_recursive(dicom_dir)
            else:
                reader = sitk.ImageSeriesReader()
                series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
                series_found = [
                    {
                        "series_uid": sid,
                        "dicom_dir": dicom_dir,
                        "series_description": "Unknown",
                        "relative_path": "",
                    }
                    for sid in series_ids
                ]

            if not series_found:
                self.logger.warning(f"No DICOM series found in {dicom_dir}")
                return output_paths

            # Process each series
            all_metadata = []

            for idx, series_info in enumerate(series_found, 1):
                series_id = series_info["series_uid"]
                series_dir = series_info["dicom_dir"]
                series_desc = series_info.get("series_description", "Unknown")
                rel_path = series_info.get("relative_path", "")

                # Get metadata
                metadata = self.get_series_metadata(series_dir, series_id)
                metadata["relative_path"] = rel_path
                all_metadata.append(metadata)

                # Generate filename
                filename = self.generate_unique_filename(
                    base_name=subject_id,
                    series_index=idx,
                    series_description=series_desc,
                    relative_path=rel_path,
                    compress=compress,
                )

                output_path = output_dir / filename

                # Convert
                success = self.convert_series_to_nifti(
                    dicom_dir=series_dir,
                    series_id=series_id,
                    output_path=output_path,
                    compress=compress,
                )

                if success:
                    output_paths.append(output_path)
                    metadata["output_path"] = str(output_path)
                    metadata["conversion_status"] = "success"
                else:
                    metadata["conversion_status"] = "failed"

            # Save metadata
            if save_metadata and all_metadata:
                metadata_path = output_dir / f"{subject_id}_series_metadata.json"
                with open(metadata_path, "w") as f:
                    json.dump(
                        {
                            "subject_id": subject_id,
                            "source_directory": str(dicom_dir),
                            "timestamp": datetime.now().isoformat(),
                            "num_series": len(series_found),
                            "series": all_metadata,
                        },
                        f,
                        indent=2,
                    )

                self.logger.info(f"Metadata saved: {metadata_path}")

            self.logger.info(
                f"Conversion complete for {subject_id}: "
                f"{len(output_paths)}/{len(series_found)} series successful"
            )

            return output_paths

        except Exception as e:
            self.logger.error(f"Error converting directory {dicom_dir}: {e}")
            return output_paths
