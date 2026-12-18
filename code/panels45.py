import matplotlib.pyplot as plt
import numpy as np
from expectile_figures import (
    Experiment,
    _third_moments,
    make_step_sizes,
    plot_experiment,
)


def simulate():
    # Reuse a single design matrix across trials. Preserve the original order of normal draws.
    n, d = 250000, 100
    betas = np.array([0.505, 0.55, 0.6])
    omega = np.array([0.2, 0.4])
    truth = np.linspace(0, 1000, d + 1)[1:]
    start = np.full(d, 10.0)
    size = make_step_sizes(n, 1e-4, betas)
    total = np.zeros((2, 4, n + 1))
    x = np.empty((n, d))
    for i in range(1, 101):
        rng = np.random.RandomState(1234 + i)
        for row in range(0, n, 2500):
            x[row : row + 2500] = rng.normal(0, 1, (2500, d))
        y = x @ truth + rng.normal(0, 1, n)
        total += _third_moments(x, y, truth, start, size, omega)
        if i % 10 == 0:
            print("Completed", i, "of 100")
    return Experiment(
        n, 100, d, 1e-4, betas, omega, 1234, truth, start, (total / 100) ** (1 / 3)
    )


def check_curves(ax, errors, number, side):
    n = np.arange(side, errors.shape[1])
    x = np.log10(n) if side else n
    for line, row in zip(ax.lines, errors):
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), np.log10(row[side:]))
    refs = ax.lines[len(errors) :]
    expected_levels = [-2]
    expected_switches = [4 if side else 10000]
    np.testing.assert_array_equal(
        [l.get_ydata()[0] for l in refs if np.all(np.diff(l.get_ydata()) == 0)],
        expected_levels,
    )
    np.testing.assert_array_equal(
        [l.get_xdata()[0] for l in refs if np.all(np.diff(l.get_xdata()) == 0)],
        expected_switches,
    )


def simulated_panels(number, ex, OUT):
    errors = ex.l3_error[number - 4]
    labels_left = None
    for side, tag in enumerate(("left", "right")):
        fig = plot_experiment(ex, ex.omegas[number - 4])
        try:
            ax, other = fig.axes[side], fig.axes[1 - side]
            ylabel = ax.get_ylabel() or other.get_ylabel()
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            handles, labels = ax.get_legend_handles_labels()
            if side and labels != labels_left:
                raise ValueError(f"Figure {number}: panel legends do not match.")
            labels_left = labels
            # Reuse the actual artists from the verified plot; reflow all text
            # on a new single-axis canvas, including originally shared labels.
            for legend in fig.legends[:]:
                legend.remove()
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            fig.delaxes(other)
            ax.set_subplotspec(fig.add_gridspec(1, 1)[0])
            fig.set_size_inches(4.8, 4.0)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.tick_params(axis="y", labelleft=True)
            ax.set_ylabel(ylabel)
            fig.legend(
                handles,
                labels,
                loc="outside lower center",
                ncols=2,
                fontsize=8.5,
                frameon=False,
                columnspacing=1.05,
                handlelength=2.1,
            )
            check_curves(ax, errors, number, side)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for artist in (ax, fig.legends[0]):
                box = artist.get_tightbbox(renderer)
                if (
                    box.x0 < -1
                    or box.y0 < -1
                    or box.x1 > fig.bbox.width + 1
                    or box.y1 > fig.bbox.height + 1
                ):
                    raise ValueError(
                        f"Figure {number} {tag}: panel or legend is clipped."
                    )
            for suffix in ("png", "svg"):
                fig.savefig(OUT / f"figure-{number}-{tag}.{suffix}", dpi=300)
        finally:
            plt.close(fig)
