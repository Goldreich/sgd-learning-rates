"""Plot log of each setting's own mean squared distance to its population optimum."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from check13 import BETAS, BURN, RATES, panel_rows, validate


def draw(path, output):
    with np.load(path, allow_pickle=False) as saved:
        data = dict(saved)
    visible = validate(data)
    z = np.log(data["mse"])
    k = np.arange(1, z.shape[1] + 1)
    colors = ("#20569B", "#008264", "#BE4428")
    styles = ("solid", (0, (3.0, 2.0)))
    # Give each panel the same vertical scale. Limits include all observations.
    low, high = np.floor(z[visible].min()) - 0.3, np.ceil(z[visible].max()) + 0.15
    with plt.rc_context({"path.simplify": False, "font.size": 13, "font.family": "DejaVu Sans",
                         "axes.edgecolor": "#7A8995", "axes.linewidth": 0.7,
                         "xtick.color": "#203145", "ytick.color": "#203145",
                         "text.color": "#162B3D"}):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.7), sharex=True, sharey=True)
        fig.subplots_adjust(left=.075, right=.99, bottom=.115, top=.855, hspace=.32, wspace=.105)
        for i, ax in enumerate(axes.flat):
            ax.set_xscale("log")
            ax.set_xlim(1, len(k))
            ax.set_ylim(low, high)
            ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1k", "10k"])
            ax.set_yticks(np.arange(4*np.ceil(low/4), high, 4))
            ax.minorticks_off()
            ax.set_facecolor("#F3F6F8")
            ax.set_axisbelow(True)
            ax.grid(color="#D7DFE6", lw=0.65)
            ax.tick_params(length=3, width=0.7, pad=4)
            model = "Asymmetric" if i >= 3 else "OLS"
            ax.set_title(rf"{model},  $\beta = {BETAS[i % 3]:g}$", fontsize=15, pad=7)
            for h, j in enumerate(panel_rows(data, i)):
                ax.plot(k, z[j], color=colors[h//2], ls=styles[h%2], lw=1.45)
        handles = [Line2D([], [], color=c, lw=2.6, label=f"Initial rate {r:g}")
                   for c, r in zip(colors, RATES)]
        handles += [Line2D([], [], color="#28323A", ls=style, lw=2.2, label=f"T = {t:,}")
                    for style, t in zip(styles, BURN)]
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
                   columnspacing=1.35, handletextpad=.55, borderaxespad=.45)
        fig.supylabel("ln(MSE)", x=.006, y=.49, fontsize=15)
        fig.supxlabel("Update (log scale)", y=.013, fontsize=15)
        fig.savefig(output / "figure-13.png", dpi=300, facecolor="white")
        plt.close(fig)
