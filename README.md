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

## ML handoff (Codex / teammate)

When training is done, follow **[ML_INTEGRATION.md](ML_INTEGRATION.md)**.

Short version:

1. Put real scenarios into `artifacts/*.npz` (64×64 contract).
2. Replace `models/metrics.json` with measured metrics only.
3. Set `is_synthetic=false` on real cases.
4. Run `streamlit run app.py` and verify maps + Model Evaluation.

## Data contract (summary)

Each NPZ should contain 64×64 arrays:

`current_fire`, `predicted_risk`, `actual_fire`, `population`, `wind_speed`, `wind_direction`, `elevation`, `vegetation`

Optional: `uncertainty`, plus metadata `population_units`, `cell_area_km2`, `is_synthetic`, `scenario_name`, bbox fields for a future geo map.

## Important

- Model scores are **not** treated as calibrated probabilities unless metrics say so.
- Missing metrics display as **N/A** — never fabricated.
- Synthetic mode shows a visible **DEMO MODE** banner.
- Recommendations are informational only; the app never issues evacuation orders.

## Project layout

```text
app.py
ML_INTEGRATION.md  # plug-in guide for ML / Codex
frontend/          # dashboard, maps, charts, explanations
core/              # risk, population, recommendations, validation
demo/              # synthetic NPZ samples + generator
models/metrics.json
artifacts/         # real ML exports (local *.npz gitignored by default)
```

## Windows note

If PowerShell blocks `Activate.ps1`, run without activating:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
