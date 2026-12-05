# FireWatch

AI-powered wildfire spread prediction and early-warning dashboard (hackathon research prototype).

## Quick start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
python -m demo.generate_samples
streamlit run app.py
```

## Roles

- **ML developer:** trains models (e.g. Google Colab) and exports `.npz` grids + `models/metrics.json`.
- **Frontend / product:** this Streamlit app — works with synthetic `demo/*.npz` until real artifacts arrive.

Drop real artifacts into `artifacts/` (create the folder if needed). The UI prefers listing both `artifacts/` and `demo/` samples.

## Data contract

Each NPZ should contain 64×64 arrays:

`current_fire`, `predicted_risk`, `actual_fire`, `population`, `wind_speed`, `wind_direction`, `elevation`, `vegetation`

Optional: `uncertainty`, plus metadata `population_units`, `cell_area_km2`, `is_synthetic`, `scenario_name`.

## Important

- Model scores are **not** treated as calibrated probabilities unless metrics say so.
- Missing metrics display as **N/A** — never fabricated.
- Synthetic mode shows a visible **DEMO MODE** banner.
- Recommendations are informational only; the app never issues evacuation orders.

## Project layout

```text
app.py
frontend/          # dashboard, maps, charts, explanations
core/              # risk, population, recommendations, validation
demo/              # synthetic NPZ samples + generator
models/metrics.json
artifacts/         # optional real ML exports (gitignored if empty)
```
