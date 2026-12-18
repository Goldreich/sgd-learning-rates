"""Compare the 36 plotted curves against visible pixels in Figure 13."""

import csv

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

PANELS = [
    (39, 445, 51, 387),
    (505, 911, 51, 387),
    (978, 1377, 51, 387),
    (49, 445, 483, 819),
    (515, 911, 483, 819),
    (981, 1377, 483, 819),
]
# Original legend colors for T and 2T at .005, .01, .02, respectively.
CODES = [0xE1DD37, 0x30123B, 0x7A0403, 0x46F884, 0xF05B12, 0x3E9BFE]


def panel_rows(i):
    """Return the six zero-based row indices for a panel, ordered by legend color."""
    j = i % 3
    rows = [2 + j * 3, 3 + j * 3, 10 + j * 2, 11 + j * 2, 16 + j * 2, 17 + j * 2]
    return np.array(rows) + (i // 3) * 21 - 1


def measure(points, targets):
    # Upper bounds on distances to line segments, sampled at intervals <=1/12 pixel.
    delta = np.diff(points, axis=0)
    n = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) * 12).astype(int))
    frac = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    pts = (
        np.repeat(points[:-1], n, axis=0) + np.repeat(delta, n, axis=0) * frac[:, None]
    )
    return cKDTree(pts).query(targets)[0]


def figure13(path, reference, output):
    with Image.open(reference) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.int32)
    packed = a[:, :, 0] * 65536 + a[:, :, 1] * 256 + a[:, :, 2]
    with np.load(path) as s:
        reg = np.log(s["historical"])
        independent = np.log(s["independent"])
    t = np.log10(np.arange(1, 40001))
    rows = []
    for i, (L, R, U, D) in enumerate(PANELS):
        j = i % 3
        inds = panel_rows(i)
        g = reg[inds]
        # Use ggplot2's default 5% expansion on both ends of each panel.
        scale = (D - U) / 1.1 / (g.max() - g.min())
        y0 = D - (D - U) / 22 + scale * g.min()
        x = L + (R - L) / 22 + t * (R - L) / 1.1 / t.max()
        for k, col in enumerate(CODES):
            y, xv = np.where(packed[U:D, L:R] == col)
            if not len(y):
                raise AssertionError(
                    f"No reference pixels for panel {i + 1}, curve {k + 1}."
                )
            targets = np.column_stack((xv + L + 0.5, y + U + 0.5))
            dd = measure(np.column_stack((x, y0 - scale * g[k])), targets)
            idx = inds[k]
            alt = ""
            if idx >= 38:
                new = y0 - scale * independent[idx - 38]
                alt = measure(np.column_stack((x, new)), targets).mean()
            rows.append(
                [
                    idx + 1,
                    "OLS" if i < 3 else "75th expectile",
                    (1, 0.75, 0.505)[j],
                    (0.005, 0.01, 0.02)[k // 2],
                    1 + k % 2,
                    len(dd),
                    dd.mean(),
                    dd.max(),
                    alt,
                ]
            )
    with output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "R_row",
                "model",
                "beta",
                "initial_step",
                "burn_in_multiple",
                "visible_pixels",
                "historical_mean_px",
                "historical_max_px",
                "corrected_mean_px",
            ]
        )
        w.writerows(rows)
    worst = max(r[7] for r in rows)
    print(
        f"Figure 13 has {sum(r[5] for r in rows)} visible colored pixels and "
        f"{len(rows)} curves. Maximum distance to the matching curve is {worst:.4f} px."
    )
    if not worst < 1.5:
        raise AssertionError("A Figure 13 curve exceeds the 1.5 pixel tolerance.")
