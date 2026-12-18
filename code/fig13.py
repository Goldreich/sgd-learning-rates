"""Figure 13. Reproduce the original trajectories and score each at its population optimum."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
N = 20_000
RUNS = 100


def schedules():
    """Keep the six undisplayed controls so all shuffled draws stay in order."""
    settings = [
        (asym, beta, step, multiple)
        for asym in (False, True)
        for step in (0.005, 0.01, 0.02)
        for beta in (1, 0.75, 0.505)
        for multiple in ((0, 1, 2) if step == 0.005 else (1, 2))
    ]
    asym, beta, step, multiple = map(np.asarray, zip(*settings))
    burn = np.log(10000 * np.sqrt(2 / 0.0001)) / 0.01
    burn_in = np.floor(multiple * burn).astype(np.int64)
    k = np.arange(1, 2 * N + 1, dtype=float)
    rate = np.where(k <= burn_in[:, None], step[:, None], 0.01 * k ** (-beta[:, None]))
    return rate, dict(asymmetric=asym, beta=beta, initial_step=step, burn_in=burn_in)


@njit(cache=True)
def calc(X, y, ix, rate, weight, intercept):
    """One trial, with an independent trajectory for each row and global decay time."""
    err = np.empty_like(rate)
    for j in range(len(rate)):
        theta = np.full(10, 100.0 / np.sqrt(10.0))
        for i in range(rate.shape[1]):
            a = ix[j, i]
            resid = y[a]
            for h in range(10):
                resid -= theta[h] * X[a, h]
            step = rate[j, i] * 2.0 * resid * (weight[j] if resid > 0 else 1.0)
            ss = 0.0
            for h in range(10):
                theta[h] += X[a, h] * step
                # The generator is zero. The asymmetric optimum has intercept q.
                diff = theta[h] - (intercept[j] if h == 0 else 0.0)
                ss += diff * diff
            err[j, i] = ss
    return err


def simulate(output, rscript):
    rates, settings = schedules()
    total = np.zeros_like(rates)
    endpoints = np.empty((RUNS, len(rates)))
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "rng.bin"
        subprocess.run([rscript, "--vanilla", HERE / "rng13.R", f], check=True)
        with f.open("rb") as fp:
            w, q = np.fromfile(fp, np.float64, 2)
            weight = np.where(settings["asymmetric"], w, 1.0)
            intercept = np.where(settings["asymmetric"], q, 0.0)
            for k in range(RUNS):
                x = np.fromfile(fp, np.float64, N * 10).reshape(N, 10)
                y = np.fromfile(fp, np.float64, N)
                ix = np.fromfile(fp, np.int32, len(rates) * 2 * N).reshape(len(rates), 2 * N)
                if ix.min() < 0 or ix.max() >= N:
                    raise ValueError("Invalid observation index.")
                single = calc(x, y, ix, rates, weight, intercept)
                # Sum each setting's own errors, never a different row's running mean.
                total += single
                endpoints[k] = single[:, -1]
                if (k + 1) % 25 == 0:
                    print(f"Figure 13 completed {k+1} of {RUNS} trials.", flush=True)
            if fp.read(1):
                raise ValueError("Unexpected trailing data for Figure 13.")
    mse = total / RUNS
    np.testing.assert_allclose(mse[:, -1], endpoints.mean(axis=0), rtol=1e-12)
    if not np.isfinite(mse).all() or np.any(mse <= 0):
        raise ValueError("Expected finite positive MSE for log plotting.")
    np.savez_compressed(output, mse=mse, trial_endpoints=endpoints,
                        target_intercept=intercept, weight_ratio=weight, **settings)
