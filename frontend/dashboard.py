"""Main FireWatch dashboard composition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from core.data_validation import (
    get_cell_area_km2,
    is_synthetic_sample,
    load_and_validate_npz,
    load_metrics,
    parse_population_units,
)
from core.population_analysis import estimate_population_exposure
from core.recommendations import SYSTEM_DISCLAIMER, recommendations_for_level
from core.risk_assessment import (
    burned_area_cells,
    classify_risk,
    dominant_risk_level,
    high_risk_territory_cells,
    thresholds_from_metrics,
)
from frontend.charts import (
    best_model_note,
    feature_importance_figure,
    metrics_table,
    model_comparison_figure,
)
from frontend.components import demo_banner, inject_styles, kpi_card, risk_badge
from frontend.explanations import factor_table, forecast_summary
from frontend.maps import (
    comparison_figure,
    fire_mask_figure,
    predicted_risk_figure,
    uncertainty_figure,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo"
MODELS_DIR = ROOT / "models"
ARTIFACT_DIR = ROOT / "artifacts"


def _discover_samples() -> list[Path]:
    paths: list[Path] = []
    for folder in (ARTIFACT_DIR, DEMO_DIR):
        if folder.exists():
            paths.extend(sorted(folder.glob("*.npz")))
    # Prefer artifacts over demo duplicates by name? Keep both; label by path.
    return paths


def _scenario_label(path: Path, sample: dict) -> str:
    raw = sample.get("scenario_name")
    if raw is not None:
        name = str(raw.item() if hasattr(raw, "item") else raw)
    else:
        name = path.stem.replace("_", " ").title()
    tag = "synthetic" if is_synthetic_sample(sample, path) else "artifact"
    return f"{name} ({tag})"


def render_dashboard() -> None:
    st.set_page_config(
        page_title="FireWatch",
        page_icon="🔥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    samples = _discover_samples()
    metrics = load_metrics(MODELS_DIR / "metrics.json")
    thresholds = thresholds_from_metrics(metrics)

    st.sidebar.markdown("### Scenario")
    if not samples:
        st.error("No NPZ samples found in `demo/` or `artifacts/`. Generate demo data first.")
        st.code("python -m demo.generate_samples")
        return

    labels = []
    loaded: dict[str, tuple[Path, dict]] = {}
    for path in samples:
        try:
            sample = load_and_validate_npz(path)
            label = _scenario_label(path, sample)
            labels.append(label)
            loaded[label] = (path, sample)
        except Exception as exc:  # noqa: BLE001 — show validation issues in UI
            st.sidebar.warning(f"Skipped {path.name}: {exc}")

    if not labels:
        st.error("All discovered NPZ files failed validation.")
        return

    selected = st.sidebar.selectbox("Historical wildfire example", labels)
    path, sample = loaded[selected]
    synthetic = is_synthetic_sample(sample, path)

    st.sidebar.markdown("### Map mode")
    map_modes = ["Current Fire", "Predicted Fire Spread", "Actual Next-Day Fire"]
    if "uncertainty" in sample:
        map_modes.append("Prediction Uncertainty")
    map_mode = st.sidebar.radio("Spatial view", map_modes)

    st.sidebar.markdown("### Model status")
    st.sidebar.markdown(
        f"- Threshold source: **{thresholds.source}**  \n"
        f"- Elevated ≥ `{thresholds.elevated:.2f}`  \n"
        f"- High ≥ `{thresholds.high:.2f}`  \n"
        f"- Metrics file: "
        f"{'loaded' if metrics else 'missing (metrics shown as N/A)'}"
    )

    # Header
    st.markdown("# FIREWATCH")
    st.markdown(
        '<p class="fw-subtitle">AI-powered Wildfire Spread Prediction & Early Warning System</p>',
        unsafe_allow_html=True,
    )

    if synthetic:
        demo_banner()

    meta_cols = st.columns(4)
    meta_cols[0].markdown(f"<div class='fw-meta'><b>Scenario</b><br>{selected}</div>", unsafe_allow_html=True)
    meta_cols[1].markdown("<div class='fw-meta'><b>Forecast horizon</b><br>24 hours</div>", unsafe_allow_html=True)
    meta_cols[2].markdown(
        f"<div class='fw-meta'><b>Dataset</b><br>{'Simulated demo' if synthetic else 'Historical artifact'}</div>",
        unsafe_allow_html=True,
    )
    meta_cols[3].markdown(
        "<div class='fw-meta'><b>Model status</b><br>"
        f"{'Demo scores' if synthetic else 'Imported artifacts'}</div>",
        unsafe_allow_html=True,
    )

    risk_classes = classify_risk(sample["predicted_risk"], thresholds)
    level = dominant_risk_level(risk_classes)
    pop_units = parse_population_units(sample)
    cell_area = get_cell_area_km2(sample)
    exposure = estimate_population_exposure(
        sample["population"],
        risk_classes,
        population_units=pop_units,
        cell_area_km2=cell_area,
        predicted_risk=sample["predicted_risk"],
        scores_are_calibrated=bool(metrics.get("scores_are_calibrated", False)),
    )

    current_area = burned_area_cells(sample["current_fire"])
    predicted_area = high_risk_territory_cells(risk_classes) + int(
        (risk_classes == 1).sum()
    )
    high_area = high_risk_territory_cells(risk_classes)

    st.markdown("### Key indicators")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Current burned area", f"{current_area} cells", "Active fire mask > 0.5")
    with k2:
        kpi_card(
            "Predicted fire-affected area",
            f"{predicted_area} cells",
            "Elevated + high model-estimated risk",
        )
    with k3:
        if exposure.value is None:
            kpi_card(exposure.label, "N/A", "Population units unverified")
        else:
            kpi_card(exposure.label, f"{exposure.value:,.0f}", "People in elevated/high cells")
    with k4:
        kpi_card("High-risk territory", f"{high_area} cells", "Model-estimated high risk only")

    st.markdown("### Main map")
    left, right = st.columns([1.55, 1.0])
    with left:
        if map_mode == "Current Fire":
            fig = fire_mask_figure(sample["current_fire"], "Current fire", active_color="#f59e0b")
        elif map_mode == "Predicted Fire Spread":
            fig = predicted_risk_figure(sample["predicted_risk"])
        elif map_mode == "Actual Next-Day Fire":
            fig = fire_mask_figure(sample["actual_fire"], "Actual next-day fire", active_color="#ef4444")
        else:
            fig = uncertainty_figure(sample["uncertainty"])
        st.plotly_chart(fig, width='stretch')
        st.caption(
            "Legend: dark = background / no fire · orange = current fire · "
            "yellow→red = elevated to high predicted model scores · grey = unknown/invalid"
        )

    with right:
        st.markdown("#### Forecast summary")
        st.write(
            forecast_summary(
                sample["predicted_risk"],
                risk_classes,
                sample["wind_speed"],
                sample["wind_direction"],
            )
        )
        st.markdown(
            f"**Dominant model-estimated risk:** {risk_badge(level)}",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Risk categories use {thresholds.source} thresholds. "
            "Model-estimated risk is not a verified real-world probability."
        )

        st.markdown("#### Recommendations")
        st.info(SYSTEM_DISCLAIMER)
        for item in recommendations_for_level(level):
            st.markdown(f"- {item}")

        st.markdown("#### Population note")
        st.caption(exposure.note)

    st.markdown("### Prediction vs reality")
    st.plotly_chart(
        comparison_figure(
            sample["current_fire"],
            sample["predicted_risk"],
            sample["actual_fire"],
        ),
        width='stretch',
    )
    actual_cells = burned_area_cells(sample["actual_fire"])
    st.caption(
        f"Actual next-day burned cells: {actual_cells}. "
        "Comparison demonstrates evaluation against historical observations"
        + (" (simulated scenario)." if synthetic else ".")
    )

    st.markdown("### Why elevated risk?")
    st.dataframe(factor_table(sample, risk_classes, metrics), width='stretch', hide_index=True)

    _render_model_evaluation(metrics)


def _render_model_evaluation(metrics: dict[str, Any]) -> None:
    st.markdown("---")
    st.markdown("## Model Evaluation")
    st.caption("Values come only from `models/metrics.json`. Missing metrics display as N/A.")

    table = metrics_table(metrics)
    st.dataframe(table, width='stretch', hide_index=True)

    note = best_model_note(metrics)
    if note:
        st.success(note)
    else:
        st.info(
            "No best-model highlight provided. "
            "FireWatch will not assume Spatial XGBoost is superior."
        )

    c1, c2 = st.columns(2)
    with c1:
        fig = model_comparison_figure(metrics)
        if fig is not None:
            st.plotly_chart(fig, width='stretch')
        else:
            st.write("Model comparison chart unavailable — no numeric metrics provided.")
    with c2:
        fig = feature_importance_figure(metrics)
        if fig is not None:
            st.plotly_chart(fig, width='stretch')
        else:
            st.write("Feature importance chart unavailable — not provided in metrics.json.")

    split = metrics.get("dataset_split")
    limits = metrics.get("forecast_limitations")
    newly = metrics.get("newly_burning_pixel_evaluation")
    if split:
        st.markdown(f"**Dataset split:** {split}")
    if newly:
        st.markdown(f"**Newly burning pixel evaluation:** {newly}")
    if limits:
        st.markdown(f"**Forecast limitations:** {limits}")
    if not metrics:
        st.warning("metrics.json missing or empty — evaluation panel shows N/A placeholders only.")
