# FireWatch — ML Integration Guide (for Codex / ML developer)

This frontend is already running on synthetic demo data.  
When training is finished, **do not rewrite the Streamlit app**. Export artifacts that match the contract below and drop them into the repo.

## What you deliver

| Deliverable | Path | Required |
|---|---|---|
| Scenario grids (one file per wildfire example) | `artifacts/*.npz` | Yes (at least 2) |
| Model evaluation metrics | `models/metrics.json` | Yes |
| Optional georeference metadata | inside each NPZ or sidecar JSON | Recommended for real map |

Do **not** put training notebooks, Colab dumps, or huge model weight files into `frontend/` or overwrite `app.py`.

`artifacts/` is gitignored for `*.npz` content by default (folder kept via `.gitkeep`). For the hackathon demo you may commit small NPZ files if the team agrees, or share them out-of-band and keep them local under `artifacts/`.

## Quick plug-in checklist

1. Export ≥2 historical scenarios as `.npz` with the exact keys below.
2. Replace `models/metrics.json` with real measured metrics (use `null` for unknown fields — never invent scores).
3. Set `is_synthetic` to `false` for real scenarios.
4. Run locally:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\streamlit.exe run app.py
```

5. Open the app → select your scenarios in the sidebar.
6. Confirm:
   - no `DEMO MODE` banner on real scenarios
   - maps render for Current / Predicted / Actual
   - Model Evaluation shows your metrics (not all `N/A`)

## NPZ contract (strict)

Every file in `artifacts/` must be a NumPy `.npz` with **64×64** arrays.

### Required arrays

| Key | Shape | Dtype intent | Meaning |
|---|---|---|---|
| `current_fire` | 64×64 | float | Current fire mask (prefer 0/1; values >0.5 treated as fire) |
| `predicted_risk` | 64×64 | float | Model scores for next-24h spread |
| `actual_fire` | 64×64 | float | Observed next-day fire mask |
| `population` | 64×64 | float | Population field |
| `wind_speed` | 64×64 | float | Wind speed |
| `wind_direction` | 64×64 | float | Wind direction (degrees) |
| `elevation` | 64×64 | float | Elevation |
| `vegetation` | 64×64 | float | Vegetation / fuel indicator |

### Optional arrays / metadata

| Key | Type | Meaning |
|---|---|---|
| `uncertainty` | 64×64 float | Prediction uncertainty map |
| `population_units` | scalar string | `density_per_km2` or `count` |
| `cell_area_km2` | scalar float | Area of one grid cell in km² |
| `is_synthetic` | scalar bool | `false` for real ML exports |
| `scenario_name` | scalar string | Human-readable case name |
| `min_lat`, `max_lat`, `min_lon`, `max_lon` | scalar float | Bounding box (enables future geo map) |

Unknown / invalid cells: use `NaN` in `predicted_risk` (and similar). Do **not** encode unknowns as `0` fire if the label is missing.

### Minimal export example (Python)

```python
import numpy as np

np.savez_compressed(
    "artifacts/case_north_ridge.npz",
    current_fire=current_fire.astype(np.float64),          # (64, 64)
    predicted_risk=predicted_risk.astype(np.float64),      # (64, 64)
    actual_fire=actual_fire.astype(np.float64),            # (64, 64)
    population=population.astype(np.float64),
    wind_speed=wind_speed.astype(np.float64),
    wind_direction=wind_direction.astype(np.float64),
    elevation=elevation.astype(np.float64),
    vegetation=vegetation.astype(np.float64),
    uncertainty=uncertainty.astype(np.float64),            # optional
    population_units=np.array("density_per_km2"),
    cell_area_km2=np.array(1.0, dtype=np.float64),
    is_synthetic=np.array(False),
    scenario_name=np.array("North Ridge 2019-08-12"),
)
```

Validate before handoff:

```python
from pathlib import Path
from core.data_validation import load_and_validate_npz

sample = load_and_validate_npz(Path("artifacts/case_north_ridge.npz"))
print(sorted(sample.keys()))
```

## metrics.json contract

Replace `models/metrics.json`. Keep this shape (extra keys are OK; missing numeric values become `N/A` in UI):

```json
{
  "scores_are_calibrated": false,
  "classification_threshold": 0.65,
  "models": {
    "persistence": {
      "precision": 0.0,
      "recall": 0.0,
      "f1": 0.0,
      "iou": 0.0,
      "average_precision": 0.0,
      "brier_score": null
    },
    "basic_xgboost": {
      "precision": 0.0,
      "recall": 0.0,
      "f1": 0.0,
      "iou": 0.0,
      "average_precision": 0.0,
      "brier_score": null
    },
    "spatial_xgboost": {
      "precision": 0.0,
      "recall": 0.0,
      "f1": 0.0,
      "iou": 0.0,
      "average_precision": 0.0,
      "brier_score": null
    }
  },
  "feature_importance": {
    "wind_speed": 0.0,
    "vegetation": 0.0,
    "elevation": 0.0,
    "proximity_to_fire": 0.0
  },
  "dataset_split": "train/val/test description",
  "forecast_limitations": "Short honest limitations text",
  "best_model": "spatial_xgboost",
  "best_model_metric": "f1",
  "newly_burning_pixel_evaluation": null
}
```

Rules:

- Put **only measured** numbers. Use `null` if not computed.
- Set `scores_are_calibrated: true` only if scores are real probabilities.
- `classification_threshold` drives High-risk cutover in the UI when provided.
- `best_model` must be justified by `best_model_metric` (do not assume Spatial XGBoost wins).

## How the frontend consumes your files

- Entry point: `app.py` → `frontend/dashboard.py`
- Discovers samples from `artifacts/*.npz` and `demo/*.npz`
- Validates via `core/data_validation.py`
- Risk classes: `core/risk_assessment.py`
- Population exposure: `core/population_analysis.py` (needs verified `population_units`)
- Metrics panel: `frontend/charts.py` reading `models/metrics.json`

No separate backend API. No auth. No database.

## What Codex should / should not change

**Do**

- Create/overwrite `artifacts/*.npz`
- Replace `models/metrics.json`
- Add a short note in commit message: which cases + which model threshold

**Do not**

- Fabricate metrics, coordinates, or SHAP values
- Rename required NPZ keys
- Change array shape away from 64×64 without coordinating with frontend
- Delete `demo/` samples (fallback for offline presentation)
- Commit secrets, Colab tokens, or huge unrelated datasets

## Acceptance test for ML handoff

- [ ] At least two real NPZ files load without validation errors
- [ ] Sidebar shows scenario names from `scenario_name`
- [ ] Real scenarios do not show DEMO MODE banner
- [ ] Predicted risk map renders
- [ ] Actual next-day fire renders
- [ ] Metrics table shows real values for available models
- [ ] Feature importance chart appears if `feature_importance` is non-empty
- [ ] If bbox fields are present, note them for a follow-up geo-map task

## If something fails

| Symptom | Likely cause |
|---|---|
| Scenario missing in sidebar | NPZ failed validation (shape/keys/Inf) |
| Always DEMO MODE | `is_synthetic=true` or file still under `demo/` |
| Population shows N/A | missing/unknown `population_units` |
| Metrics all N/A | empty/`null` fields in `metrics.json` |
| App won't start | dependencies — reinstall from `requirements.txt` |

Primary frontend contact path for questions: keep NPZ/metrics contracts stable; ask before changing shapes or key names.
