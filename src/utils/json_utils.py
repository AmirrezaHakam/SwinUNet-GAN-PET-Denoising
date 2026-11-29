"""
JSON Utilities for handling numpy types and Path objects
"""

import json
import numpy as np
from pathlib import Path
from typing import Any, Dict


class NumpyEncoder(json.JSONEncoder):
    """
    Custom JSON Encoder that converts numpy types and Path objects to Python native types.

    Examples:
        >>> import json
        >>> data = {"value": np.float32(3.14), "path": Path("/some/path")}
        >>> json.dumps(data, cls=NumpyEncoder)
    """

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, Path):
            return str(obj)
        return super(NumpyEncoder, self).default(obj)


def save_json(data: Dict[str, Any], filepath: Path, indent: int = 2) -> None:
    """
    Save dictionary to JSON with support for numpy types.

    Args:
        data: Dictionary to save
        filepath: Output file path
        indent: Indentation spacing (default: 2)

    Examples:
        >>> from pathlib import Path
        >>> data = {"count": np.int64(42), "values": np.array([1, 2, 3])}
        >>> save_json(data, Path("output.json"))
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, cls=NumpyEncoder, ensure_ascii=False)


def load_json(filepath: Path) -> Dict[str, Any]:
    """
    Load JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Dictionary loaded from file

    Examples:
        >>> data = load_json(Path("input.json"))
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"JSON file not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def convert_numpy_types(obj: Any) -> Any:
    """
    Recursively convert numpy types to Python native types.

    This function is useful for converting existing data before saving.

    Args:
        obj: Object to convert (dict, list, numpy type, etc.)

    Returns:
        Converted object with Python native types

    Examples:
        >>> data = {"value": np.float32(3.14), "array": np.array([1, 2, 3])}
        >>> converted = convert_numpy_types(data)
        >>> type(converted["value"])
        <class 'float'>
    """
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, Path):
        return str(obj)
    else:
        return obj


def json_serial(obj: Any) -> Any:
    """
    JSON serializer for use with json.dump(default=json_serial).

    This function is simpler than NumpyEncoder and useful for specific cases.

    Args:
        obj: Object to serialize

    Returns:
        Serializable version

    Raises:
        TypeError: If type is not serializable

    Examples:
        >>> import json
        >>> data = {"value": np.float32(3.14)}
        >>> json.dumps(data, default=json_serial)
    """
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Type {type(obj)} not serializable")
