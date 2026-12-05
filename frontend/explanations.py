"""Explainability helpers — only use provided model/data signals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.risk_assessment import elevated_or_high_mask


def forecast_summary(
    predicted_risk: np.ndarray,
    risk_classes: np.ndarray,
    wind_speed: np.ndarray,
    wind_direction: np.ndarray,
) -> str:
    mask = elevated_or_high_mask(risk_classes)
    if not np.any(mask):
        return "No elevated wildfire spread risk detected in the monitored area based on current model scores."

    yy, xx = np.where(mask)
    cy, cx = float(yy.mean()), float(xx.mean())
    h, w = predicted_risk.shape
    ns = "northern" if cy < h / 3 else "southern" if cy > 2 * h / 3 else "central"
    ew = "western" if cx < w / 3 else "eastern" if cx > 2 * w / 3 else "central"
    region = {
        ("northern", "eastern"): "northeastern part",
        ("northern", "western"): "northwestern part",
        ("southern", "eastern"): "southeastern part",
        ("southern", "western"): "southwestern part",
        ("northern", "central"): "northern sector",
        ("southern", "central"): "southern sector",
        ("central", "eastern"): "eastern sector",
        ("central", "western"): "western sector",
        ("central", "central"): "central part",
    }[(ns, ew)]

    wind = float(np.nanmean(wind_speed))
    direction = float(np.nanmean(wind_direction))
    return (
        f"Elevated wildfire spread risk detected in the {region} of the monitored area. "
        f"Mean wind speed in-scene is approximately {wind:.1f} with prevailing direction "
        f"~{direction:.0f}° (grid-relative environmental fields)."
    )


def factor_table(
    sample: dict[str, np.ndarray],
    risk_classes: np.ndarray,
    metrics: dict[str, Any],
) -> pd.DataFrame:
    """Build factor interpretations from available inputs only — no invented SHAP."""
    rows: list[dict[str, str]] = []
    mask = elevated_or_high_mask(risk_classes)
    current = sample["current_fire"]
    if np.any(mask):
        near_fire = float(np.nanmean(current[mask]))
        rows.append(
            {
                "Factor": "Proximity to existing fire",
                "Interpretation": (
                    "High contribution"
                    if near_fire > 0.25
                    else "Present near elevated-risk cells"
                ),
                "Scope": "Derived from input fire mask",
            }
        )

    if "wind_speed" in sample and np.any(mask):
        rows.append(
            {
                "Factor": "Wind speed",
                "Interpretation": f"Mean {float(np.nanmean(sample['wind_speed'][mask])):.1f} in elevated/high cells",
                "Scope": "Environmental field",
            }
        )

    if "vegetation" in sample and np.any(mask):
        veg = float(np.nanmean(sample["vegetation"][mask]))
        rows.append(
            {
                "Factor": "Vegetation",
                "Interpretation": "Available fuel" if veg > 0.4 else "Limited fuel signal",
                "Scope": "Environmental field",
            }
        )

    if "elevation" in sample and np.any(mask):
        elev = float(np.nanmean(sample["elevation"][mask]))
        rows.append(
            {
                "Factor": "Terrain elevation",
                "Interpretation": f"Local mean elevation ~{elev:.0f}",
                "Scope": "Environmental field",
            }
        )

    importance = metrics.get("feature_importance")
    if isinstance(importance, dict) and importance:
        top = sorted(
            ((k, v) for k, v in importance.items() if isinstance(v, (int, float))),
            key=lambda kv: kv[1],
            reverse=True,
        )[:5]
        for name, value in top:
            rows.append(
                {
                    "Factor": str(name),
                    "Interpretation": f"Importance weight {float(value):.3f}",
                    "Scope": "Global model importance (not per-pixel)",
                }
            )

    shap = metrics.get("shap_values")
    if shap is not None:
        rows.append(
            {
                "Factor": "SHAP",
                "Interpretation": "SHAP payload detected in metrics — inspect ML export for details",
                "Scope": "Provided by ML developer",
            }
        )

    if not rows:
        rows.append(
            {
                "Factor": "Unavailable",
                "Interpretation": "No supported explanation signals in the current artifacts",
                "Scope": "—",
            }
        )

    return pd.DataFrame(rows)
