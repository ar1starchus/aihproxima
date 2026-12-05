"""Shared Streamlit UI helpers and styling."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(1200px 600px at 10% -10%, #1e293b 0%, #0b1220 45%, #070b14 100%);
        color: #e5e7eb;
    }
    h1, h2, h3, h4 {
        font-family: "IBM Plex Sans", "Segoe UI", sans-serif !important;
        letter-spacing: 0.02em;
    }
    .fw-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: -0.6rem;
        margin-bottom: 1.2rem;
    }
    .fw-kpi {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid #1f2937;
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        min-height: 110px;
    }
    .fw-kpi .label {
        color: #94a3b8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .fw-kpi .value {
        color: #f8fafc;
        font-size: 1.7rem;
        font-weight: 650;
        margin-top: 0.35rem;
    }
    .fw-kpi .hint {
        color: #64748b;
        font-size: 0.8rem;
        margin-top: 0.25rem;
    }
    .fw-banner {
        background: #7c2d12;
        border: 1px solid #ea580c;
        color: #ffedd5;
        padding: 0.85rem 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .fw-meta {
        color: #94a3b8;
        font-size: 0.92rem;
    }
    div[data-testid="stSidebar"] {
        background: #0a0f1a;
        border-right: 1px solid #1f2937;
    }
</style>
"""


def inject_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def kpi_card(label: str, value: str, hint: str = "") -> None:
    st.markdown(
        f"""
        <div class="fw-kpi">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def demo_banner() -> None:
    st.markdown(
        '<div class="fw-banner">DEMO MODE — Synthetic data is being displayed. '
        "This is not a real wildfire forecast.</div>",
        unsafe_allow_html=True,
    )


def risk_badge(level: str) -> str:
    colors = {
        "Low": "#22c55e",
        "Elevated": "#eab308",
        "High": "#ef4444",
        "Unknown": "#6b7280",
    }
    color = colors.get(level, "#6b7280")
    return f"<span style='color:{color};font-weight:700'>{level}</span>"
