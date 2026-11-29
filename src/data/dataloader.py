"""DataLoader factory for the 2D PET denoising dataset."""

from typing import Tuple

from torch.utils.data import DataLoader

from .dataset import PETDataset


def get_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders from a config dict.

    Args:
        config: Configuration dictionary containing ``paths``, ``training``,
            ``data``, and ``image`` sections.

    Returns:
        Tuple of ``(train_loader, val_loader, test_loader)``.
    """
    train_csv = config["paths"]["train_csv"]
    val_csv = config["paths"]["val_csv"]
    test_csv = config["paths"]["test_csv"]

    batch_size = config["training"]["batch_size"]
    num_workers = config.get("dataloader", {}).get(
        "num_workers", config["training"].get("num_workers", 4)
    )
    image_size = config.get("image", {}).get("size", 256)
    normalize_method = config.get("data", {}).get("normalize_method", "minmax")
    percentile_range = tuple(config.get("data", {}).get("percentile_range", (1.0, 99.0)))
    augment_config = config.get("data", {}).get("augmentation", {})

    train_dataset = PETDataset(
        csv_path=train_csv,
        mode="train",
        image_size=image_size,
        normalize_method=normalize_method,
        percentile_range=percentile_range,
        augment_config=augment_config,
    )
    val_dataset = PETDataset(
        csv_path=val_csv,
        mode="val",
        image_size=image_size,
        normalize_method=normalize_method,
        percentile_range=percentile_range,
    )
    test_dataset = PETDataset(
        csv_path=test_csv,
        mode="test",
        image_size=image_size,
        normalize_method=normalize_method,
        percentile_range=percentile_range,
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "prefetch_factor": 2 if num_workers > 0 else None,
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader
