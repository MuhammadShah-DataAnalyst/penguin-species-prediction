"""Explain a prediction by comparing a penguin with each species' averages."""
import pandas as pd

LABELS = {
    "bill_length_mm": ("Bill length", "mm"),
    "bill_depth_mm": ("Bill depth", "mm"),
    "flipper_length_mm": ("Flipper length", "mm"),
    "body_mass_g": ("Body mass", "g"),
}


def explain(penguin, species, data):
    """Return simple English reasons for and against the predicted species."""
    means = data.groupby("species")[list(LABELS)].mean()
    reasons = []
    for column, (label, unit) in LABELS.items():
        value = penguin[column]
        closest = (means[column] - value).abs().idxmin()
        mark = "Supports" if closest == species else "Points to " + closest
        reasons.append(f"{label} {value:g} {unit}: closest to the {closest} average "
                       f"({means.loc[closest, column]:.1f} {unit}). {mark}.")
    seen = sorted(data.loc[data["island"] == penguin["island"], "species"].unique())
    reasons.append(f"Species recorded on {penguin['island']} island: {', '.join(seen)}.")
    return reasons
