"""Validate Figure 13 data and export final estimates for the 36 plotted curves."""

import csv
from statistics import NormalDist

import numpy as np

BETAS = (1.0, 0.75, 0.505)
RATES = (0.005, 0.01, 0.02)
BURN = (1416, 2832)


def panel_rows(data, i):
    """Look up panel i by model and beta; within each rate, shorter burn-in first."""
    mask = (data["asymmetric"] == (i >= 3)) & (data["beta"] == BETAS[i % 3])
    rows = []
    for step in RATES:
        for burn in BURN:
            (idx,) = np.flatnonzero(
                mask & (data["initial_step"] == step) & (data["burn_in"] == burn)
            )
            rows.append(idx)
    return rows


def validate(data):
    y = data["mse"]
    ends = data["trial_endpoints"]
    if y.shape != (42, 40000) or ends.shape != (100, 42):
        raise ValueError("Unexpected Figure 13 dimensions.")
    if not np.isfinite(y).all() or np.any(y <= 0) or np.any(ends < 0):
        raise ValueError("Invalid Figure 13 error value.")
    np.testing.assert_allclose(y[:, -1], ends.mean(axis=0), rtol=1e-12, atol=1e-14)
    q = NormalDist().inv_cdf(0.75)
    w = 1 + q / (NormalDist().pdf(q) - 0.25*q)
    np.testing.assert_allclose(data["target_intercept"], np.where(data["asymmetric"], q, 0))
    np.testing.assert_allclose(data["weight_ratio"], np.where(data["asymmetric"], w, 1))
    visible = [j for i in range(6) for j in panel_rows(data, i)]
    if len(set(visible)) != 36 or sorted(visible) != list(np.flatnonzero(data["burn_in"])):
        raise ValueError("Expected 36 unique settings and six unplotted controls.")
    return visible


def figure13(src, output):
    with np.load(src, allow_pickle=False) as archive:
        data = dict(archive)
    rows = validate(data)
    se = data["trial_endpoints"].std(axis=0, ddof=1) / np.sqrt(100)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row_1based", "model", "beta", "initial_rate", "burn_in",
                         "updates", "trials", "final_mse", "mcse"])
        for j in rows:
            writer.writerow([
                j + 1, "Asymmetric" if data["asymmetric"][j] else "OLS",
                data["beta"][j], data["initial_step"][j], data["burn_in"][j],
                40000, 100, data["mse"][j, -1], se[j],
            ])
    print("Figure 13 checked 42 means against 100 trial endpoints each. Exported 36 curves.")
