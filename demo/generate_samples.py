"""Generate synthetic 64x64 demo NPZ samples for FireWatch development."""

from __future__ import annotations

from pathlib import Path

import numpy as np

RNG = np.random.default_rng(42)
SIZE = 64
OUT_DIR = Path(__file__).resolve().parent


def _blob(center: tuple[int, int], radius: float, soft: float = 1.5) -> np.ndarray:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    dist = np.sqrt((yy - center[0]) ** 2 + (xx - center[1]) ** 2)
    return np.clip(1.0 - dist / (radius * soft), 0.0, 1.0)


def _make_scenario(
    name: str,
    fire_center: tuple[int, int],
    fire_radius: float,
    wind_u: float,
    wind_v: float,
    spread_shift: tuple[int, int],
) -> dict[str, np.ndarray]:
    current = (_blob(fire_center, fire_radius) > 0.45).astype(np.float64)

    # Spread bias from wind
    pred_center = (
        fire_center[0] + spread_shift[0],
        fire_center[1] + spread_shift[1],
    )
    proximity = _blob(pred_center, fire_radius + 6, soft=1.8)
    wind_speed = np.full((SIZE, SIZE), np.hypot(wind_u, wind_v), dtype=np.float64)
    wind_speed += RNG.normal(0, 0.4, (SIZE, SIZE))
    wind_speed = np.clip(wind_speed, 0, None)

    wind_direction = np.full(
        (SIZE, SIZE),
        (np.degrees(np.arctan2(wind_v, wind_u)) + 360) % 360,
        dtype=np.float64,
    )

    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    elevation = 800 + 12 * yy + 4 * xx + RNG.normal(0, 20, (SIZE, SIZE))
    vegetation = 0.35 + 0.45 * _blob((40, 40), 28, soft=2.0) + RNG.normal(0, 0.05, (SIZE, SIZE))
    vegetation = np.clip(vegetation, 0, 1)

    predicted_risk = (
        0.55 * proximity
        + 0.20 * (wind_speed / (wind_speed.max() + 1e-6))
        + 0.15 * vegetation
        + 0.10 * current
    )
    predicted_risk = np.clip(predicted_risk + RNG.normal(0, 0.03, (SIZE, SIZE)), 0, 1)

    # Actual next-day fire: noisy realization near prediction
    actual = ((predicted_risk > 0.55) | (current > 0.5)).astype(np.float64)
    flip = RNG.random((SIZE, SIZE))
    actual[(flip < 0.02) & (actual == 0)] = 1.0
    actual[(flip > 0.98) & (actual == 1) & (current == 0)] = 0.0

    # Population density (people per km²), higher in SW corner settlements
    population = 40 + 900 * _blob((50, 12), 14, soft=1.6) + 200 * _blob((20, 50), 10)
    population = np.clip(population + RNG.normal(0, 8, (SIZE, SIZE)), 0, None)

    uncertainty = np.clip(0.08 + 0.35 * (1 - proximity) * vegetation, 0, 1)

    # Mark a few unknown cells
    unknown = RNG.random((SIZE, SIZE)) < 0.01
    predicted_risk = predicted_risk.astype(np.float64)
    predicted_risk[unknown] = np.nan

    return {
        "current_fire": current,
        "predicted_risk": predicted_risk,
        "actual_fire": actual,
        "population": population.astype(np.float64),
        "wind_speed": wind_speed.astype(np.float64),
        "wind_direction": wind_direction.astype(np.float64),
        "elevation": elevation.astype(np.float64),
        "vegetation": vegetation.astype(np.float64),
        "uncertainty": uncertainty.astype(np.float64),
        "population_units": np.array("density_per_km2"),
        "cell_area_km2": np.array(1.0, dtype=np.float64),
        "is_synthetic": np.array(True),
        "scenario_name": np.array(name),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = [
        (
            "sample_01.npz",
            "Northern Ridge — synthetic",
            (22, 28),
            5.5,
            3.5,
            1.0,
            (-4, 5),
        ),
        (
            "sample_02.npz",
            "Valley Corridor — synthetic",
            (36, 40),
            7.0,
            -2.0,
            4.5,
            (3, -6),
        ),
    ]

    for filename, name, center, radius, wu, wv, shift in scenarios:
        payload = _make_scenario(name, center, radius, wu, wv, shift)
        path = OUT_DIR / filename
        np.savez_compressed(path, **payload)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
