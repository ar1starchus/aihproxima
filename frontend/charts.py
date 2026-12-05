"""Charts for model evaluation and feature importance."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from core.data_validation import metric_or_na

METRIC_KEYS = (
    "precision",
    "recall",
    "f1",
    "iou",
    "average_precision",
    "brier_score",
)

MODEL_KEYS = (
    ("persistence", "Persistence"),
    ("basic_xgboost", "Basic XGBoost"),
    ("spatial_xgboost", "Spatial XGBoost"),
)

BG = "#0b1220"


def metrics_table(metrics: dict[str, Any]) -> pd.DataFrame:
    models = metrics.get("models", {}) if isinstance(metrics.get("models"), dict) else {}
    rows = []
    for key, label in [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("iou", "IoU"),
        ("average_precision", "Average Precision"),
        ("brier_score", "Brier Score"),
    ]:
        row = {"Metric": label}
        for model_key, model_label in MODEL_KEYS:
            model_data = models.get(model_key, {}) if isinstance(models, dict) else {}
            value = None
            if isinstance(model_data, dict):
                value = model_data.get(key)
            row[model_label] = metric_or_na(value)
        rows.append(row)
    return pd.DataFrame(rows)


def model_comparison_figure(metrics: dict[str, Any]) -> go.Figure | None:
    models = metrics.get("models", {})
    if not isinstance(models, dict) or not models:
        return None

    fig = go.Figure()
    has_data = False
    for model_key, model_label in MODEL_KEYS:
        model_data = models.get(model_key)
        if not isinstance(model_data, dict):
            continue
        xs, ys = [], []
        for key, label in [
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1"),
            ("iou", "IoU"),
            ("average_precision", "AP"),
        ]:
            value = model_data.get(key)
            if isinstance(value, (int, float)):
                xs.append(label)
                ys.append(float(value))
                has_data = True
        if xs:
            fig.add_trace(go.Bar(name=model_label, x=xs, y=ys))

    if not has_data:
        return None

    fig.update_layout(
        barmode="group",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color="#d1d5db"),
        title="Model comparison (reported metrics only)",
        yaxis=dict(range=[0, 1], gridcolor="#1f2937"),
        xaxis=dict(gridcolor="#1f2937"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=40, r=20, t=60, b=40),
        height=360,
    )
    return fig


def feature_importance_figure(metrics: dict[str, Any]) -> go.Figure | None:
    importance = metrics.get("feature_importance")
    if not isinstance(importance, dict) or not importance:
        return None

    names = list(importance.keys())
    values = []
    for name in names:
        try:
            values.append(float(importance[name]))
        except (TypeError, ValueError):
            return None

    order = sorted(range(len(values)), key=lambda i: values[i])
    names = [names[i] for i in order]
    values = [values[i] for i in order]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color="#f59e0b",
        )
    )
    fig.update_layout(
        title="Global feature importance (model-level, not per-pixel)",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color="#d1d5db"),
        xaxis=dict(gridcolor="#1f2937"),
        yaxis=dict(gridcolor="#1f2937"),
        margin=dict(l=120, r=20, t=50, b=40),
        height=360,
    )
    return fig


def best_model_note(metrics: dict[str, Any]) -> str | None:
    highlight = metrics.get("best_model")
    criterion = metrics.get("best_model_metric")
    if not highlight or not criterion:
        return None
    return f"Best model by {criterion}: {highlight}"
