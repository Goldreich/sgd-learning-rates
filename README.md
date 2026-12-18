# Designing Optimal Learning Rates for SGD

**Theoretical Guarantees for Burn-in and Decaying Schedules**

Qianqian Lei, Jiaqi Li, Or Goldreich, Sung-Yi Lin and Wei Biao Wu

Simulation code, numerical results and plots for all 13 figures in the *Journal of Time Series Analysis* manuscript. The experiments compare learning-rate schedules in linear regression, expectile regression and Gaussian mean estimation.

**Figure 7 uses a new sample.** The original seeds were unavailable. Its two panels and CSV use the same fixed-seed reconstruction. For the other figures the reference images are the manuscript panels. Some experiments retain the original normalization, labeling and averaging conventions to reproduce the displayed curves. See [reproduction notes](REPRODUCIBILITY.md) for the exact settings and limitations.

## Run the experiments

Install [uv](https://docs.astral.sh/uv/) and [R](https://cran.r-project.org/). The launcher uses Python 3.12 and selects the numerical and plotting packages for each figure. Put `Rscript` on your path or set `RSCRIPT` to the executable. The R scripts use base R.

```sh
git clone https://github.com/Goldreich/sgd-learning-rates.git
cd sgd-learning-rates

# Redraw and check the figures using the saved data.
uv run --python 3.12 python run.py

# Rerun the simulations, compare the arrays and redraw all figures.
uv run --python 3.12 python run.py --rerun

# Run only the two main expectile experiments.
uv run --python 3.12 python run.py --figures 4 5 --rerun
```

New files go to `reproduced/`. The [data](data/) and [reference figures](figures/) remain unchanged. Figures 4 and 5 run together, as do Figures 6 and 8. For a checksum check alone, run `python run.py --integrity` with standard Python.

## Figure index

| Figure | Experiment | Code | Numerical results | Plots |
|:--|:--|:--|:--|:--|
| 1 | Linear regression | [Notebook](notebooks/Figure_01_Linear_Regression.ipynb) | [CSV](data/figure_01_curves.csv) | [Left](figures/figure-1-left.png) · [Right](figures/figure-1-right.png) |
| 2 | Linear regression with burn-in | [Python](code/fig23.py) | [NPZ](data/figure-2-reconstructed.npz) | [Left](figures/figure-2-left.png) · [Right](figures/figure-2-right.png) |
| 3 | Expectile regression | [Python](code/fig23.py) | [NPZ](data/figure-3-reconstructed.npz) | [Left](figures/figure-3-left.png) · [Right](figures/figure-3-right.png) |
| 4 | Expectile regression with burn-in, ω = 0.2 | [Python](code/expectile_figures.py) · [Panels](code/panels45.py) | [NPZ](data/expectile_l3_errors.npz) · [Settings](data/expectile_metadata.json) | [Left](figures/figure-4-left.png) · [Right](figures/figure-4-right.png) |
| 5 | Expectile regression with burn-in, ω = 0.4 | [Python](code/expectile_figures.py) · [Panels](code/panels45.py) | [NPZ](data/expectile_l3_errors.npz) · [Settings](data/expectile_metadata.json) | [Left](figures/figure-5-left.png) · [Right](figures/figure-5-right.png) |
| 6 | Least squares with mini-batches | [R](code/fig68.R) | [RDS](data/fig68.rds) | [a](figures/figure-6-1.png) · [b](figures/figure-6-2.png) · [c](figures/figure-6-3.png) · [d](figures/figure-6-4.png) |
| 7 | Gaussian mean estimation, new seeds | [Notebook](notebooks/Figure_07_Gaussian_Mean.ipynb) | [CSV](data/figure_07_curves.csv) | [Left](figures/figure-7-left.png) · [Right](figures/figure-7-right.png) |
| 8 | Asymmetric regression with mini-batches | [R](code/fig68.R) | [RDS](data/fig68.rds) | [a](figures/figure-8-1.png) · [b](figures/figure-8-2.png) · [c](figures/figure-8-3.png) · [d](figures/figure-8-4.png) |
| 9 | Scalar least squares | [Python](code/fig9_10.py) | [NPZ](data/fig9.npz) | [Left](figures/figure-9-left.png) · [Right](figures/figure-9-right.png) |
| 10 | Expectile regression, mean squared error | [Python](code/fig9_10.py) | [NPZ](data/fig10.npz) | [Left](figures/figure-10-left.png) · [Right](figures/figure-10-right.png) |
| 11 | Scalar expectile regression | [R](code/Figure_11_Expectile_Regression.R) | [Curves](data/figure_11_curves.csv) · [Path](data/figure_11_path.csv) | [Left](figures/figure-11-left.png) · [Right](figures/figure-11-right.png) |
| 12 | Burn-in with a global decay index | [Python](code/fig12.py) | [NPZ](data/fig12.npz) | [Left](figures/figure-12-left.png) · [Right](figures/figure-12-right.png) |
| 13 | Burn-in durations and initial steps | [Python](code/fig13.py) · [R draws](code/rng13.R) | [NPZ](data/fig13.npz) | [All panels](figures/figure-13.png) |

The [Python runner for Figures 1, 7 and 11](code/extra.py) includes the two notebook simulations and checks the R output. Figures 4 and 5 also have separate SVG files in [figures/](figures/).

## Inspect the data

For Figures 4 and 5 the first index selects the expectile weight, the second selects a schedule and the third selects the update. Each pair of panels uses the same underlying trajectories.

```python
import numpy as np

with np.load("data/expectile_l3_errors.npz") as data:
    errors = data["l3_error"]

# Final errors for each weight, with the no-burn-in schedule first.
print(errors[:, :, -1])
```

See [reproduction notes](REPRODUCIBILITY.md) for the array layouts, random seeds, historical calculations and the checks performed on each plot.
