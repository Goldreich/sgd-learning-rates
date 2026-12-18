"""Numerical reconstructions of Figures 9 and 10. Match the figure files, including the historical definition at zero."""

import io

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit

SPECS = {
    9: (1, 100000, 100, 0.0, 0.55),
    10: (10, 10000, 99, 0.4, 0.505),
}


@njit(cache=True)
def run(x, eps, initial, rho, rates):
    # Use the estimation error as state for y = x @ truth + eps.
    out = np.empty_like(rates)
    for j in range(len(rates)):
        v = initial.copy()
        # Original convention in the early linear notebook gives a spike in Fig. 10.
        out[j, 0] = v.sum() ** 2
        for k in range(1, len(x)):
            r = -eps[k - 1]
            for h in range(x.shape[1]):
                r += x[k - 1, h] * v[h]
            wt = 1.0 if rho == 0 else (rho if r < 0 else 1 - rho)
            sq = 0.0
            for h in range(x.shape[1]):
                v[h] -= rates[j, k] * wt * r * x[k - 1, h]
                sq += v[h] * v[h]
            out[j, k] = sq / x.shape[1]
    return out


def recreate(num):
    d, n, count, omega, beta = SPECS[num]
    truth = np.arange(1.0, d + 1) / d
    k = np.maximum(1.0, np.arange(n, dtype=float))
    rates = np.stack((np.full(n, 0.05), k ** (-beta), 0.05 * k ** (-beta)))
    total = np.zeros_like(rates)
    for i in range(1, count + 1):
        rng = np.random.RandomState(i)
        x = rng.standard_normal((n, d))
        eps = rng.standard_normal(n)
        total += run(x, eps, -truth, omega, rates)
    return total / count


def render(num, y, side):
    t = np.arange(y.shape[1])
    with np.errstate(divide="ignore"):
        x = np.log10(t) if side else t
    fig, ax = plt.subplots()
    for j, lab, c in (
        (2, "Mixture Learning rate", "#EF476F"),
        (0, "Constant Learning rate", "#FFD166"),
        (1, "Decreasing Learning rate", "#2B9FC9"),
    ):
        ax.plot(
            x, np.log10(y[j]), label=lab, color=c, linewidth=0.5 if num == 9 else 1.0
        )
    ax.set_xlabel("log(N steps)" if side else "N steps")
    ax.set_ylabel("log_MSE" if num == 9 and side == 0 else "log(MSE)")
    ax.set_title("MSE Convergence")
    ax.legend(loc="upper right")
    ax.grid()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    return np.asarray(Image.open(buf).convert("RGB"))
