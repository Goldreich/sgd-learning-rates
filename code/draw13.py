"""Replot the original Figure 13 values in Matplotlib."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from check13 import CODES, panel_rows


def draw(path, output):
    with np.load(path) as s:
        log_mse = np.log(s["historical"])
    x = np.arange(1, log_mse.shape[1] + 1)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, ax in enumerate(axes.flat):
        j = i % 3
        inds = panel_rows(i)
        model = "OLS" if i < 3 else "75th expectile"
        beta = (1, 0.75, 0.505)[j]
        ax.set_title(rf"{model}, $\beta={beta}$", fontsize=11)
        ax.set_facecolor("#ededed")
        ax.set_axisbelow(True)
        ax.grid(color="white", which="major")
        for k, row in enumerate(inds):
            rate = (0.005, 0.01, 0.02)[k // 2]
            label = rf"$\gamma_0={rate}$, " + ("T" if k % 2 == 0 else "2T")
            ax.semilogx(x, log_mse[row], color=f"#{CODES[k]:06x}", label=label, lw=1.25)
        ax.set_xlabel("SGD iterate")
        ax.set_ylabel("ln(MSE)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False, ncols=3)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(output / "figure-13-replot.png", dpi=170)
    plt.close(fig)
