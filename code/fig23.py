"""Reproduce Figures 2 and 3 from the archived error series or simulation."""

import io

import matplotlib
import numpy as np
from numba import njit
from PIL import Image

matplotlib.use("Agg")
from matplotlib import pyplot as plt

# Row order in Figure 2's l3_error array: control, then three burn-in schedules.
FIG2_DELTA = 1e-4
FIG2_BETAS = (0.505, 0.6, 0.55, 0.505)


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
        control = FIG2_BETAS[0]
        steps = [FIG2_DELTA ** (1 - control) * np.maximum(k, 1) ** (-control)]
        for b in FIG2_BETAS[1:]:
            g = np.full(n, FIG2_DELTA ** (1 - b))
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
        # Draw in legend order, looking up each exponent by its data row.
        styles = [(0, "#2B9FC9"), (1, "#FFD166"), (3, "#DF74B6"), (2, "#2AA72F")]
        for j, color in styles:
            beta = FIG2_BETAS[j]
            gamma0 = FIG2_DELTA ** (1 - beta)
            schedule = "No burn-in" if j == 0 else "Burn-in"
            label = (
                rf"{schedule}, $\gamma_0=\delta^{{1-\beta}}\approx {gamma0:.5f}$, "
                rf"$\beta={beta}$"
            )
            a.plot(x, np.log10(curves[j]), label=label, color=color)
        a.axvline(
            x=4 if side else 10000,
            color="red",
            linestyle="--",
            linewidth=1,
            label=r"Burn-in $T=1/\delta=10000$",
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
