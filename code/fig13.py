"""Simulate Figure 13 using base R for the original sequence of random draws."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
N = 20_000
RUNS = 100


def schedules():
    """Return rows in simulation order, first OLS then asymmetric loss."""
    settings = [
        (beta, step, multiple)
        for step in (0.005, 0.01, 0.02)
        for beta in (1, 0.75, 0.505)
        for multiple in ((0, 1, 2) if step == 0.005 else (1, 2))
    ]
    t = np.arange(1, 2 * N + 1, dtype=float)
    burn = np.log(10000 * np.sqrt(2 / 0.0001)) / 0.01
    return np.array(
        [
            np.where(t <= multiple * burn, step, 0.01 * t ** (-beta))
            for beta, step, multiple in settings * 2
        ]
    )


@njit(cache=True)
def calc(X, y, ix, rate, w):
    # The generator is zero. Both models record squared distance to zero.
    out = np.empty_like(rate)
    for j in range(len(rate)):
        theta = np.full(10, 100 / np.sqrt(10.0))
        for i in range(rate.shape[1]):
            a = ix[j, i]
            resid = y[a]
            for h in range(10):
                resid -= theta[h] * X[a, h]
            step = rate[j, i] * 2 * resid * (w if j >= 21 and resid > 0 else 1.0)
            ss = 0.0
            for h in range(10):
                theta[h] += X[a, h] * step
                ss += theta[h] ** 2
            out[j, i] = ss
    return out


def simulate(output, rscript):
    rates = schedules()
    avg = np.zeros_like(rates)
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "rng.bin"
        subprocess.run([rscript, "--vanilla", HERE / "rng13.R", f], check=True)
        with f.open("rb") as fp:
            w = np.fromfile(fp, np.float64, 1)[0]
            for k in range(1, RUNS + 1):
                x = np.fromfile(fp, np.float64, N * 10).reshape(N, 10)
                y = np.fromfile(fp, np.float64, N)
                ix = np.fromfile(fp, np.int32, 42 * 2 * N).reshape(42, 2 * N)
                single = calc(x, y, ix, rates, w)
                avg = ((k - 1) * avg + single) / k
                if k % 25 == 0:
                    print(f"Figure 13 completed {k} of {RUNS} runs.", flush=True)
            if fp.read(1):
                raise ValueError("Unexpected trailing random data for Figure 13.")
    # Preserve a historical indexing error for agreement with the figure.
    # At run k, rows 39–42 used the current means of rows 29–32 in place
    # of their own previous means. Only the last such update affects the
    # displayed curves. The independent field records the unmixed means.
    historical = avg.copy()
    historical[38:42] = ((RUNS - 1) * avg[28:32] + single[38:42]) / RUNS
    np.savez_compressed(output, historical=historical, independent=avg[38:42])
