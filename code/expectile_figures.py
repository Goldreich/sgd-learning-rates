"""Simulate the two expectile levels in Figures 4 and 5.

Both time axes use the same Monte Carlo L3 errors. The design excludes
an intercept and the gradient uses half the asymmetric squared loss.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit


@dataclass
class Experiment:
    n_steps: int
    runs: int
    dimension: int
    delta: float
    betas: np.ndarray
    omegas: np.ndarray
    seed: int
    truth: np.ndarray
    initial: np.ndarray
    l3_error: np.ndarray


def make_step_sizes(n_steps, delta, betas):
    """One no-burn-in curve and one burn-in curve for each exponent."""
    betas = np.asarray(betas, dtype=float)
    steps = np.arange(1, n_steps + 1, dtype=float)
    burn_in = int(np.ceil(1 / delta))
    prefactors = delta ** (1 - betas)
    schedules = np.empty((len(betas) + 1, n_steps))
    schedules[0] = prefactors[0] * steps ** (-betas[0])
    local_steps = np.maximum(steps - burn_in, 1)
    for index, (beta, prefactor) in enumerate(zip(betas, prefactors), start=1):
        schedules[index] = np.where(
            steps <= burn_in, prefactor, prefactor * local_steps ** (-beta)
        )
    return schedules


@njit(cache=True)
def _third_moments(covariates, responses, truth, initial, schedules, omegas):
    """Compute |theta_n - truth|_2^3 for every curve on one shared data stream."""
    n_steps, dimension = covariates.shape
    n_curves = schedules.shape[0]
    theta = np.empty((len(omegas), n_curves, dimension))
    moments = np.empty((len(omegas), n_curves, n_steps + 1))
    initial_squared_error = np.sum((initial - truth) ** 2)
    for omega_index in range(len(omegas)):
        for curve in range(n_curves):
            theta[omega_index, curve] = initial
            moments[omega_index, curve, 0] = initial_squared_error**1.5

    for step in range(n_steps):
        for omega_index in range(len(omegas)):
            omega = omegas[omega_index]
            for curve in range(n_curves):
                residual = -responses[step]
                for coordinate in range(dimension):
                    residual += (
                        covariates[step, coordinate]
                        * theta[omega_index, curve, coordinate]
                    )
                weight = omega if residual < 0 else 1 - omega
                gain = schedules[curve, step] * weight * residual
                squared_error = 0.0
                for coordinate in range(dimension):
                    theta[omega_index, curve, coordinate] -= (
                        gain * covariates[step, coordinate]
                    )
                    error = theta[omega_index, curve, coordinate] - truth[coordinate]
                    squared_error += error * error
                moments[omega_index, curve, step + 1] = squared_error**1.5
    return moments


def plot_experiment(experiment, omega):
    import matplotlib.pyplot as plt

    matches = np.flatnonzero(np.isclose(experiment.omegas, omega))
    if len(matches) != 1:
        raise ValueError("The requested expectile level must occur exactly once.")
    errors = experiment.l3_error[matches[0]]
    steps = np.arange(experiment.n_steps + 1)
    betas = experiment.betas
    prefactors = experiment.delta ** (1 - betas)
    labels = [rf"No burn-in: $\beta={betas[0]:g}$, $\gamma_0={prefactors[0]:.5f}$"] + [
        rf"Burn-in: $\beta={beta:g}$, $\gamma_0={prefactor:.5f}$"
        for beta, prefactor in zip(betas, prefactors)
    ]
    colors = ["#2B9FC9", "#2AA72F", "#DF74B6", "#EAAA60"]
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.5), sharey=True, constrained_layout=True
    )
    for panel, ax in enumerate(axes):
        mask = steps >= (1 if panel else 0)
        horizontal = np.log10(steps[mask]) if panel else steps[mask]
        for curve, label in enumerate(labels):
            ax.plot(
                horizontal,
                np.log10(errors[curve, mask]),
                label=label,
                color=colors[curve % len(colors)],
                linewidth=1.1,
            )
        burn_in = int(np.ceil(1 / experiment.delta))
        if burn_in <= experiment.n_steps:
            ax.axvline(
                np.log10(burn_in) if panel else burn_in,
                color="#D9534F",
                linestyle="--",
                linewidth=1,
                label=rf"$T={burn_in:,}$",
            )
        ax.axhline(
            0.5 * np.log10(experiment.delta),
            color="#555555",
            linestyle=":",
            linewidth=1.2,
            label=rf"$\sqrt{{\delta}}={np.sqrt(experiment.delta):g}$",
        )
        ax.set_xlabel(r"$\log_{10} n$" if panel else r"Iteration $n$")
        ax.set_ylabel(r"$\log_{10} L_3$ error")
        ax.grid(alpha=0.35)
        ax.legend(fontsize=7, loc="lower left" if panel else "upper right")
    fig.suptitle(rf"Expectile regression: $\omega={omega:g}$")
    return fig


def save_outputs(experiment, output_dir):
    import matplotlib
    import matplotlib.pyplot as plt
    import numba

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "expectile_l3_errors.npz", l3_error=experiment.l3_error
    )
    metadata = {
        "n_steps": experiment.n_steps,
        "runs": experiment.runs,
        "dimension": experiment.dimension,
        "delta": experiment.delta,
        "l3_threshold": float(np.sqrt(experiment.delta)),
        "burn_in": int(np.ceil(1 / experiment.delta)),
        "betas": experiment.betas.tolist(),
        "prefactors": (experiment.delta ** (1 - experiment.betas)).tolist(),
        "omegas": experiment.omegas.tolist(),
        "seed": experiment.seed,
        "trial_seeds": [experiment.seed + i + 1 for i in range(experiment.runs)],
        "truth": experiment.truth.tolist(),
        "initial": experiment.initial.tolist(),
        "covariates": "iid N(0, I_d), no intercept",
        "noise": "iid N(0, 1), independent of covariates",
        "loss_normalization": "half the asymmetric squared loss, as in the original notebook",
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "numba_version": numba.__version__,
    }
    (output_dir / "expectile_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    for omega in experiment.omegas:
        figure = plot_experiment(experiment, omega)
        number = 4 if np.isclose(omega, 0.2) else 5 if np.isclose(omega, 0.4) else None
        stem = f"figure-{number}-expectile" if number else f"expectile-omega-{omega:g}"
        for extension in ("png", "svg"):
            figure.savefig(output_dir / f"{stem}.{extension}", dpi=240)
        plt.close(figure)
