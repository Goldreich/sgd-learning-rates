"""Reconstruct Figure 12 with the global time index at the switch."""

import io

import numpy as np
from fig9_10 import plt, run
from PIL import Image

N = 250000
ORDER = ["no burn-in, 0.505", "burn-in, 1", "burn-in, 0.75", "burn-in, 0.505"]


def recreate():
    # At the switch, decay uses the absolute iteration index k.
    t = np.arange(N, dtype=float)
    rates = [0.01 * np.maximum(t, 1) ** (-0.505)]
    for b in (1.0, 0.75, 0.505):
        row = np.full(N, 0.01)
        row[10000:] = 0.01 * t[10000:] ** (-b)
        rates.append(row)
    rates = np.array(rates)
    total = np.zeros_like(rates)
    for seed in range(124, 224):
        rng = np.random.RandomState(seed)
        total += run(
            rng.randn(N, 10), rng.randn(N), 10.0 - np.arange(1, 11) * 0.1, 0.4, rates
        )
    return total


def render(v, side):
    f, a = plt.subplots()
    x = np.arange(v.shape[1])
    with np.errstate(divide="ignore"):
        if side:
            x = np.log10(x)
    for j in [0, 1, 3, 2] if side else [0, 1, 2, 3]:
        beta = [0.505, 1, 0.75, 0.505][j]
        c = ["green", "#FFD166", "#2B9FC9", "#EF476F"][j]
        kind = "No Burn-in" if not j else "Hybrid" if side and j >= 2 else "Burn-in"
        a.plot(
            x,
            np.log10(v[j]),
            label=kind + r", $\gamma_0=\sqrt{\delta}=0.01$, $\beta$=" + str(beta),
            color=c,
        )
    a.axhline(-4, color="red", linestyle="--", linewidth=1, label=r"$\delta=0.0001$")
    a.axvline(
        4 if side else 1e4,
        color="red",
        linestyle="--",
        linewidth=1,
        label=r"burn in T=1/$\delta$=10000",
    )
    a.legend(loc="lower left" if side else "upper right", fontsize="x-small")
    # Match the left panel's outer margin (one eighth of a pixel). No changes to data or axis limits.
    a.set_ylabel("log MSE", labelpad=4 if side else 4 + 0.125 * 72 / 100)
    a.set_title("MSE Convergence")
    a.set_xlabel("log N steps" if side else "N steps")
    a.grid()
    buf = io.BytesIO()
    f.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(f)
    return np.asarray(Image.open(buf).convert("RGB"))
