"""Validation helpers for FireWatch NPZ artifacts and metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import numpy as np

REQUIRED_ARRAYS = (
    "current_fire",
    "predicted_risk",
    "actual_fire",
    "population",
    "wind_speed",
    "wind_direction",
    "elevation",
    "vegetation",
)

OPTIONAL_ARRAYS = ("uncertainty",)

EXPECTED_SHAPE = (64, 64)


class ValidationError(Exception):
    """Raised when artifact validation fails."""


def _as_float_grid(name: str, array: Any) -> np.ndarray:
    if not isinstance(array, np.ndarray):
        raise ValidationError(f"'{name}' must be a NumPy array.")
    if array.shape != EXPECTED_SHAPE:
        raise ValidationError(
            f"'{name}' must have shape {EXPECTED_SHAPE}, got {array.shape}."
        )
    grid = np.asarray(array, dtype=np.float64)
    if not np.isfinite(grid).all():
        # Allow NaN as unknown; reject Inf
        if np.isinf(grid).any():
            raise ValidationError(f"'{name}' contains non-finite infinite values.")
    return grid


def load_and_validate_npz(path: Path | str) -> dict[str, np.ndarray]:
    """Load an NPZ sample and validate required spatial fields."""
    path = Path(path)
    if not path.exists():
        raise ValidationError(f"NPZ file not found: {path}")

    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            missing = [name for name in REQUIRED_ARRAYS if name not in keys]
            if missing:
                raise ValidationError(
                    f"NPZ '{path.name}' is missing required arrays: {', '.join(missing)}"
                )

            result: dict[str, np.ndarray] = {}
            for name in REQUIRED_ARRAYS:
                result[name] = _as_float_grid(name, data[name])

            for name in OPTIONAL_ARRAYS:
                if name in keys:
                    result[name] = _as_float_grid(name, data[name])

            # Optional unit / metadata flags
            if "population_units" in keys:
                units = data["population_units"]
                result["population_units"] = np.asarray(units)
            if "is_synthetic" in keys:
                result["is_synthetic"] = np.asarray(data["is_synthetic"])
            if "scenario_name" in keys:
                result["scenario_name"] = np.asarray(data["scenario_name"])
            if "cell_area_km2" in keys:
                result["cell_area_km2"] = np.asarray(data["cell_area_km2"], dtype=np.float64)
    except OSError as exc:
        raise ValidationError(f"Failed to read NPZ '{path}': {exc}") from exc

    return result


def parse_population_units(sample: dict[str, np.ndarray]) -> str | None:
    """Return verified population unit label, or None if unknown."""
    raw = sample.get("population_units")
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            return None
        value = str(raw.item() if raw.shape == () else raw.flat[0]).strip().lower()
    else:
        value = str(raw).strip().lower()

    allowed = {
        "density_per_km2": "density_per_km2",
        "people_per_km2": "density_per_km2",
        "count": "count",
        "people": "count",
    }
    return allowed.get(value)


def get_cell_area_km2(sample: dict[str, np.ndarray], default: float = 1.0) -> float:
    raw = sample.get("cell_area_km2")
    if raw is None:
        return default
    value = float(np.asarray(raw).reshape(-1)[0])
    if value <= 0 or not np.isfinite(value):
        return default
    return value


def is_synthetic_sample(sample: dict[str, np.ndarray], path: Path | None = None) -> bool:
    flag = sample.get("is_synthetic")
    if flag is not None:
        return bool(np.asarray(flag).reshape(-1)[0])
    if path is not None and "demo" in path.as_posix().lower():
        return True
    return False


def load_metrics(path: Path | str) -> dict[str, Any]:
    """Parse metrics.json. Missing file or fields become empty/None — never invent values."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def metric_or_na(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float) and not np.isfinite(value):
        return "N/A"
    if isinstance(value, str) and not value.strip():
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.4f}" if isinstance(value, float) else str(value)
    return str(value)
