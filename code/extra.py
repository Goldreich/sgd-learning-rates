"""Reproduce Figures 1 and 11 and the fixed-seed reconstruction of Figure 7."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

SCHEDULES = ("mixture", "constant", "decreasing")
RATES = np.array([0.5, 0.1, 0.05, 0.01])


def _linear():
    """Return empirical L3 errors, including the initial state."""
    n, d, runs = 20_000, 10, 100
    seeds = range(13_579, 13_579 + runs)
    truth = 100.0 * np.arange(1, d + 1)
    decay = np.arange(1, n, dtype=float) ** (-0.505)
    rates = np.column_stack((0.05 * decay, np.full(n - 1, 0.05), decay))
    cubes = np.zeros((n, len(SCHEDULES)))

    for start in range(0, runs, 25):
        batch = seeds[start : start + 25]
        features = np.empty((len(batch), n, d))
        noise = np.empty((len(batch), n))
        for i, seed in enumerate(batch):
            # Drawing full blocks preserves the order of the original samples.
            rng = np.random.RandomState(seed)
            features[i] = rng.standard_normal((n, d))
            noise[i] = rng.standard_normal(n)

        error = np.broadcast_to(-truth, (len(batch), len(SCHEDULES), d)).copy()
        cubes[0] += len(batch) * np.linalg.norm(truth) ** 3
        for k, eta in enumerate(rates, 1):
            a = features[:, k - 1, :]
            residual = np.einsum("rd,rsd->rs", a, error) - noise[:, k - 1, None]
            error -= (eta * residual)[:, :, None] * a[:, None, :]
            cubes[k] += np.sum(np.sum(error**2, axis=2) ** 1.5, axis=0)
    return np.cbrt(cubes / runs)


def _gaussian():
    """The original Figure 7 seeds are unknown. Use a new sample for each run."""
    runs, steps = 1_000, 1_000
    observations = np.empty((runs, steps))
    for i in range(runs):
        observations[i] = np.random.RandomState(i + 1).normal(0, 10, steps)
    x = np.full((runs, len(RATES)), 10.0)
    mse = np.empty((steps, len(RATES)))
    for k in range(steps):
        x += RATES * (observations[:, k, None] - x)
        mse[k] = np.mean(x**2, axis=0)
    return mse


def _draw_linear(path, steps, errors, logs, right):
    x = np.log10(steps[1:]) if right else steps
    y = logs[1:] if right else errors
    colors = ("#EF476F", "#FFD166", "#2B9FC9")
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
    for i, (name, color) in enumerate(zip(SCHEDULES, colors)):
        ax.plot(
            x,
            y[:, i],
            label=name.capitalize() + " Learning rate",
            color=color,
            linewidth=1 if i == 0 else 0.5,
        )
    ax.set(
        xlabel=r"$\log_{10} n$" if right else "N steps",
        ylabel=r"$\log_{10} E_n$" if right else "3rd Moment error",
        title="3rd Moment Convergence",
    )
    if not right:
        ax.set_ylim(0, 1)
    ax.grid(True)
    ax.legend(loc="lower left" if right else "upper right")
    fig.savefig(path, dpi=300 if right else 100, bbox_inches="tight")
    plt.close(fig)


def _draw_gaussian(path, steps, logs, right):
    x = np.log(steps) if right else steps
    fig = plt.figure(figsize=(744 / 72, 496 / 72), dpi=72)
    ax = fig.add_axes([43 / 744, 38 / 496, 670 / 744, 435 / 496])
    for i, rate in enumerate(RATES):
        ax.plot(x, logs[:, i], label=f"Step Size = {rate:g}", linewidth=1.5)
    # Retain the historical labels. Both panels average before taking logs.
    ax.set(
        xlabel="Log of Iteration Number" if right else "Iteration",
        ylabel="Average Log of Mean Squared Error"
        if right
        else "Log of Average Mean Squared Error",
        title="SGD Convergence: Log of Average Mean Squared Error Across Simulations "
        "with Different Step Sizes (1000 Simulations)",
    )
    ax.grid(True)
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=72)
    plt.close(fig)


def _rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def _read_csv(path):
    return np.loadtxt(path, delimiter=",", skiprows=1)


def _check11(reference, curves, log_time):
    """Measure the distance of visible curve pixels to the three simulated lines."""
    image = _rgb(reference).astype(int)
    n, logs = curves[:, 0], curves[:, 4:]
    # The 1230 by 952 reference uses base R margins and 4% axis expansion.
    x0, x1, y0, y1 = 157.44, 1149.36, 157.44, 756.16
    position = np.log(n) / np.log(n[-1]) if log_time else (n - 1) / (n[-1] - 1)
    x = x0 + (position + 0.04) * (x1 - x0) / 1.08
    y = y0 + (logs / logs[:, 0].min() + 0.04) * (y1 - y0) / 1.08

    count, worst = 0, 0.0
    for i, color in enumerate(((255, 0, 0), (0, 0, 255), (0, 0, 0))):
        rows, cols = np.where((np.abs(image - color) < 55).all(2))
        # Exclude axes and legend.
        use = (
            (rows > 170)
            & (cols > 175)
            & (cols < 1130)
            & (rows < 743)
            & ~((cols >= 846) & (rows < 322))
        )
        targets = np.column_stack((cols[use], rows[use])) + 0.5
        if len(targets) == 0:
            raise AssertionError(f"Missing curve {SCHEDULES[i]} in {reference.name}")
        # Sample each line segment at intervals of at most one thirtieth of a pixel.
        points = np.column_stack((x, y[:, i]))
        delta = np.diff(points, axis=0)
        size = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1) * 30).astype(int))
        fraction = np.arange(size.sum()) - np.repeat(size.cumsum() - size, size)
        fraction = fraction / np.repeat(size, size)
        samples = np.repeat(points[:-1], size, axis=0) + fraction[:, None] * np.repeat(
            delta, size, axis=0
        )
        distances = cKDTree(samples).query(targets)[0]
        worst = max(worst, distances.max())
        count += len(distances)
    if worst >= 1.0:
        raise AssertionError(
            f"{reference.name} has a curve discrepancy of {worst:.4f} px"
        )
    print(
        f"{reference.name} checked {count} curve pixels, maximum distance {worst:.4f} px."
    )


def _expectile(root, out):
    """Run the complete single-trajectory R experiment, including plotting."""
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        raise RuntimeError("Set RSCRIPT to the Rscript executable or add it to PATH.")
    script = root / "code" / "Figure_11_Expectile_Regression.R"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        subprocess.run([rscript, "--vanilla", str(script)], cwd=work, check=True)
        for stem in ("path", "curves"):
            name = f"figure_11_{stem}.csv"
            fresh = work / "data" / name
            np.testing.assert_allclose(
                _read_csv(fresh),
                _read_csv(root / "data" / name),
                rtol=1e-10,
                atol=1e-12,
            )
            shutil.copyfile(fresh, out / name)
        curves = _read_csv(out / "figure_11_curves.csv")
        for side, suffix in (("left", "loglog"), ("right", "log")):
            name = f"figure-11-{side}.png"
            shutil.copyfile(
                work / "Figures" / f"MSE_expectile_{suffix}.png", out / name
            )
            _check11(root / "figures" / name, curves, side == "left")


def run(num, root, rerun):
    """Verify one figure. Figure 11 always runs its short R script."""
    root = Path(root).resolve()
    out = root / "reproduced"
    out.mkdir(exist_ok=True)
    if num == 11:
        return _expectile(root, out)
    if num == 1:
        steps, simulate, log = np.arange(20_000), _linear, np.log10
    elif num == 7:
        steps, simulate, log = np.arange(1, 1_001), _gaussian, np.log
        print("Figure 7 uses a fixed-seed reconstruction.")
    else:
        raise ValueError(f"Unsupported figure {num}")

    path = root / "data" / f"figure_{num:02d}_curves.csv"
    saved = _read_csv(path)
    count = len(SCHEDULES) if num == 1 else len(RATES)
    values = simulate() if rerun else saved[:, 1 : count + 1]
    logs = log(values)
    table = np.column_stack((steps, values, logs))
    np.testing.assert_allclose(table, saved, rtol=1e-10, atol=1e-12)
    if rerun:
        with path.open(encoding="utf-8") as source:
            header = source.readline().strip()
        np.savetxt(
            out / path.name,
            table,
            fmt=["%d"] + ["%.17g"] * (count * 2),
            header=header,
            comments="",
            delimiter=",",
        )
    for side in ("left", "right"):
        name = f"figure-{num}-{side}.png"
        with plt.style.context("default"):
            if num == 1:
                _draw_linear(out / name, steps, values, logs, side == "right")
            else:
                _draw_gaussian(out / name, steps, logs, side == "right")
        np.testing.assert_array_equal(_rgb(out / name), _rgb(root / "figures" / name))
        print(f"{name} matches the reference pixel for pixel.")
