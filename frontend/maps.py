"""Plotly spatial maps for FireWatch grids."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

COLOR_BG = "#0b1220"
COLOR_ORANGE = "#f59e0b"
COLOR_YELLOW = "#fbbf24"
COLOR_RED = "#ef4444"
COLOR_GREY = "#6b7280"


def _base_layout(title: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(color="#e5e7eb", size=16)),
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        font=dict(color="#d1d5db", family="IBM Plex Sans, Segoe UI, sans-serif"),
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(title="X grid cell", showgrid=False, zeroline=False, color="#9ca3af"),
        yaxis=dict(
            title="Y grid cell",
            showgrid=False,
            zeroline=False,
            color="#9ca3af",
            autorange="reversed",
            scaleanchor="x",
            scaleratio=1,
        ),
        coloraxis_colorbar=dict(title=""),
    )


def fire_mask_figure(mask: np.ndarray, title: str, active_color: str = COLOR_ORANGE) -> go.Figure:
    grid = np.asarray(mask, dtype=np.float64)
    display = np.where(np.isfinite(grid), grid, np.nan)
    # Unknown cells as grey via custom colorscale overlay
    z = np.where(np.isnan(display), -1.0, np.where(display > 0.5, 1.0, 0.0))

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            colorscale=[
                [0.0, COLOR_GREY],
                [0.33, COLOR_BG],
                [0.66, COLOR_BG],
                [1.0, active_color],
            ],
            zmin=-1,
            zmax=1,
            showscale=False,
            hovertemplate="y=%{y}<br>x=%{x}<br>value=%{z}<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout(title))
    return fig


def predicted_risk_figure(
    scores: np.ndarray,
    title: str = "Predicted fire spread (model scores, not calibrated probabilities)",
) -> go.Figure:
    grid = np.asarray(scores, dtype=np.float64)
    fig = go.Figure(
        data=go.Heatmap(
            z=grid,
            colorscale=[
                [0.0, COLOR_BG],
                [0.35, "#1f2937"],
                [0.55, COLOR_YELLOW],
                [0.75, COLOR_ORANGE],
                [1.0, COLOR_RED],
            ],
            zmin=0,
            zmax=1,
            colorbar=dict(title=dict(text="Model score", side="right")),
            hovertemplate="y=%{y}<br>x=%{x}<br>score=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout(title))
    return fig


def uncertainty_figure(uncertainty: np.ndarray) -> go.Figure:
    grid = np.asarray(uncertainty, dtype=np.float64)
    fig = go.Figure(
        data=go.Heatmap(
            z=grid,
            colorscale=[
                [0.0, COLOR_BG],
                [0.4, "#334155"],
                [0.7, "#a78bfa"],
                [1.0, "#f472b6"],
            ],
            colorbar=dict(title=dict(text="Uncertainty", side="right")),
            hovertemplate="y=%{y}<br>x=%{x}<br>uncertainty=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout("Prediction uncertainty"))
    return fig


def comparison_figure(
    current: np.ndarray,
    predicted_classes_or_scores: np.ndarray,
    actual: np.ndarray,
) -> go.Figure:
    """Simple RGB composite: orange=current, yellow=predicted high, red=actual."""
    cur = np.asarray(current, dtype=np.float64)
    pred = np.asarray(predicted_classes_or_scores, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)

    pred_bin = np.where(np.isfinite(pred), (pred >= 0.55).astype(float), 0.0)
    cur_bin = np.where(np.isfinite(cur), (cur > 0.5).astype(float), 0.0)
    act_bin = np.where(np.isfinite(act), (act > 0.5).astype(float), 0.0)

    rgb = np.zeros((cur.shape[0], cur.shape[1], 3))
    rgb[..., 0] = np.clip(0.25 + 0.75 * act_bin + 0.45 * pred_bin, 0, 1)
    rgb[..., 1] = np.clip(0.15 + 0.70 * pred_bin + 0.35 * cur_bin, 0, 1)
    rgb[..., 2] = np.clip(0.10 + 0.20 * cur_bin, 0, 1)

    fig = go.Figure(data=go.Image(z=(rgb * 255).astype(np.uint8)))
    layout = _base_layout(
        "Comparison — current (warm), predicted (yellow), actual next-day (red)"
    )
    layout["xaxis"] = dict(visible=False)
    layout["yaxis"] = dict(visible=False, autorange="reversed")
    fig.update_layout(**layout)
    return fig
