"""Population exposure estimates for predicted wildfire risk areas."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.risk_assessment import elevated_or_high_mask


@dataclass(frozen=True)
class PopulationExposure:
    value: float | None
    label: str
    units_known: bool
    method: str
    note: str


def estimate_population_exposure(
    population: np.ndarray,
    risk_classes: np.ndarray,
    *,
    population_units: str | None,
    cell_area_km2: float = 1.0,
    predicted_risk: np.ndarray | None = None,
    scores_are_calibrated: bool = False,
) -> PopulationExposure:
    """
    Estimate people living in elevated/high risk cells.

    Never treat this as casualties. If population units are unknown,
    return no numeric estimate.
    """
    disclaimer = (
        "This is not a prediction of casualties, injuries, or evacuations. "
        "It estimates people living in model-estimated elevated/high-risk areas."
    )

    if population_units is None:
        return PopulationExposure(
            value=None,
            label="Population living in elevated-risk areas",
            units_known=False,
            method="unavailable",
            note="Population units are unknown — numeric exposure is hidden. " + disclaimer,
        )

    pop = np.asarray(population, dtype=np.float64)
    mask = elevated_or_high_mask(risk_classes)
    valid = np.isfinite(pop) & mask

    if (
        scores_are_calibrated
        and predicted_risk is not None
        and population_units == "density_per_km2"
    ):
        risk = np.asarray(predicted_risk, dtype=np.float64)
        joint = np.isfinite(risk) & np.isfinite(pop)
        expected = float(np.sum(risk[joint] * pop[joint] * cell_area_km2))
        return PopulationExposure(
            value=expected,
            label="Expected population exposure (calibrated scores)",
            units_known=True,
            method="expected_calibrated",
            note=disclaimer,
        )

    if population_units == "density_per_km2":
        exposed = float(np.sum(pop[valid] * cell_area_km2))
    elif population_units == "count":
        exposed = float(np.sum(pop[valid]))
    else:
        return PopulationExposure(
            value=None,
            label="Population living in elevated-risk areas",
            units_known=False,
            method="unavailable",
            note="Unrecognized population units — numeric exposure is hidden. " + disclaimer,
        )

    return PopulationExposure(
        value=exposed,
        label="Population living in elevated-risk areas",
        units_known=True,
        method="risk_class_sum",
        note=disclaimer,
    )
