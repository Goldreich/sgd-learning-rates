"""Reproduce Figures 2 and 3, including the original zero rows and legend order."""

import io

import matplotlib
import numpy as np
from numba import njit
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt


@njit
def run(x, y, steps, theta, rho):
    e = np.zeros((len(steps), len(x)))
    for j in range(len(steps)):
        b = np.full(len(theta), 10.0)
        e[j, 0] = np.linalg.norm(b - theta)
        for k in range(1, len(x)):
            r = np.dot(x[k - 1], b) - y[k - 1]
            weight = rho if r < 0 else 1 - rho
            b -= steps[j, k] * (weight * (x[k - 1] * r))
            e[j, k] = np.linalg.norm(b - theta)
    return e


def calc(num):
    # Retain the zero row in both historical calculations.
    if num == 2:
        n, d, reps, seed, rho = 250000, 100, 11, 1234, 0.5
        k = np.arange(n, dtype=float)
        steps = [0.0001 ** (1 - 0.505) * np.maximum(k, 1) ** (-0.505)]
        for b in [0.6, 0.55, 0.505]:
            g = np.full(n, 0.0001 ** (1 - b))
            g[10000] = 0
            g[10001:] *= (k[10001:] - 10000) ** (-b)
            steps.append(g)
    else:
        n, d, reps, seed, rho = 100000, 10, 100, 0, 0.4
        k = np.arange(n, dtype=float)
        steps = [
            np.full(n, 0.05),
            np.maximum(k, 1) ** (-0.505),
            0.05 * np.maximum(k, 1) ** (-0.505),
        ]
    theta = np.linspace(0, 1000, d + 1)[1:]
    sums = np.zeros((len(steps), n))
    for trial in range(1, reps):
        rng = np.random.RandomState(seed + trial)
        a = rng.normal(0, 1, (n, d))
        y = a @ theta + rng.normal(0, 1, n)
        sums += run(a, y, np.asarray(steps), theta, rho) ** 3
    return (sums / reps) ** (1 / 3)


def draw(num, curves, side):
    f, a = plt.subplots()
    x = np.arange(curves.shape[1])
    if side:
        with np.errstate(divide="ignore"):
            x = np.log10(x)
    if num == 3:
        for j, lab, c, width in [
            (2, "Mixture Learning rate", "#EF476F", 1),
            (0, "Constant Learning rate", "#FFD166", 0.5),
            (1, "Decreasing Learning rate", "#2B9FC9", 0.5),
        ]:
            a.plot(x, np.log10(curves[j]), label=lab, color=c, linewidth=width)
        a.set_xlabel("log(N steps)" if side else "N steps")
        a.legend(loc="lower left" if side else "upper right")
    if num == 2:
        # The saved left panel omits '=0.01' in its first legend entry.
        lab0 = r"No Burn-in, $\gamma_0=\delta^{1-\beta}$, $\beta$=0.505"
        for j, lab, c in [
            (0, lab0, "#2B9FC9"),
            (1, r"Burn-in, $\gamma_0=\delta^{1-\beta}=0.025$, $\beta$=0.6", "#FFD166"),
            (
                3,
                r"Burin-in, $\gamma_0=\delta^{1-\beta}=0.016$, $\beta$=0.55",
                "#DF74B6",
            ),
            (2, r"Burn-in, $\gamma_0=\delta^{1-\beta}=0.01$, $\beta$=0.505", "#2AA72F"),
        ]:
            a.plot(
                x,
                np.log10(curves[j]),
                label=lab.replace("Burin-in", "Burn-in") if side else lab,
                color=c,
            )
        a.axvline(
            x=4 if side else 10000,
            color="red",
            linestyle="--",
            linewidth=1,
            label=r"burn in T=1/$\delta$=10000",
        )
        a.set_xlabel("log N steps" if side else "N steps")
        a.legend(loc="lower left" if side else "upper right", fontsize="x-small")
    a.set_ylabel("log(3rd Moment error)")
    a.set_title("3rd Moment Convergence")
    a.grid()
    buf = io.BytesIO()
    f.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(f)
    return Image.open(buf).convert("RGB")
