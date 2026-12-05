"""Transform model scores into understandable risk categories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Experimental thresholds — clearly labeled when validation thresholds are absent.
DEFAULT_ELEVATED = 0.35
DEFAULT_HIGH = 0.65


@dataclass(frozen=True)
class RiskThresholds:
    elevated: float = DEFAULT_ELEVATED
    high: float = DEFAULT_HIGH
    source: str = "experimental"


def thresholds_from_metrics(metrics: dict | None) -> RiskThresholds:
    """Use ML-provided classification threshold when available."""
    if not metrics:
        return RiskThresholds()

    raw = metrics.get("classification_threshold")
    if raw is None:
        raw = metrics.get("selected_threshold")
    if raw is None:
        return RiskThresholds()

    try:
        high = float(raw)
    except (TypeError, ValueError):
        return RiskThresholds()

    if not np.isfinite(high) or high <= 0 or high >= 1:
        return RiskThresholds()

    elevated = max(0.05, high * 0.55)
    return RiskThresholds(elevated=elevated, high=high, source="validation")


def classify_risk(
    predicted_risk: np.ndarray,
    thresholds: RiskThresholds | None = None,
) -> np.ndarray:
    """
    Return integer risk map:
      -1 = unknown / invalid
       0 = low
       1 = elevated
       2 = high
    """
    thresholds = thresholds or RiskThresholds()
    scores = np.asarray(predicted_risk, dtype=np.float64)
    classes = np.full(scores.shape, -1, dtype=np.int8)

    valid = np.isfinite(scores)
    classes[valid & (scores < thresholds.elevated)] = 0
    classes[valid & (scores >= thresholds.elevated) & (scores < thresholds.high)] = 1
    classes[valid & (scores >= thresholds.high)] = 2
    return classes


def risk_summary(risk_classes: np.ndarray) -> dict[str, int]:
    flat = risk_classes.ravel()
    return {
        "low": int(np.sum(flat == 0)),
        "elevated": int(np.sum(flat == 1)),
        "high": int(np.sum(flat == 2)),
        "unknown": int(np.sum(flat == -1)),
    }


def dominant_risk_level(risk_classes: np.ndarray) -> str:
    summary = risk_summary(risk_classes)
    if summary["high"] > 0:
        return "High"
    if summary["elevated"] > 0:
        return "Elevated"
    if summary["low"] > 0:
        return "Low"
    return "Unknown"


def burned_area_cells(mask: np.ndarray) -> int:
    """Count active / burned cells. NaN treated as unknown, not non-burning."""
    grid = np.asarray(mask, dtype=np.float64)
    valid = np.isfinite(grid)
    return int(np.sum(valid & (grid > 0.5)))


def high_risk_territory_cells(risk_classes: np.ndarray) -> int:
    return int(np.sum(risk_classes == 2))


def elevated_or_high_mask(risk_classes: np.ndarray) -> np.ndarray:
    return (risk_classes == 1) | (risk_classes == 2)
