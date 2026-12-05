"""Informational guidance based on model-estimated risk levels."""

from __future__ import annotations

RECOMMENDATIONS: dict[str, list[str]] = {
    "Low": [
        "Continue monitoring official wildfire updates.",
        "Maintain awareness of local weather conditions.",
    ],
    "Elevated": [
        "Review local emergency preparedness guidance.",
        "Monitor changes in wind conditions.",
        "Identify available emergency information sources.",
    ],
    "High": [
        "Check official emergency alerts immediately.",
        "Follow instructions from local emergency authorities.",
        "Do not approach active wildfire areas.",
    ],
    "Unknown": [
        "Insufficient model output to recommend actions.",
        "Rely on official emergency information sources.",
    ],
}

SYSTEM_DISCLAIMER = (
    "Informational guidance only — not official emergency instructions. "
    "FireWatch never issues evacuation orders."
)


def recommendations_for_level(level: str) -> list[str]:
    return list(RECOMMENDATIONS.get(level, RECOMMENDATIONS["Unknown"]))
