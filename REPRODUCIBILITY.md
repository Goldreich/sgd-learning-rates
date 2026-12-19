# Reproduction notes

The [figure index](README.md#figure-index) links each experiment to its simulation code, numerical arrays and reference images. The checks below compare the generated outputs with those files.

## Data and conventions

### Figures 1–5 · Third-moment error

Let S be the sum of the cubed Euclidean distances from the generating coefficient vector at a given update. The empirical L³ error over R paths is `(S/R)^(1/3)`. Figures 1, 4 and 5 use this normalization. In the Gaussian designs without an intercept, the covariate has mean zero and is independent of the noise. At the generating vector the residual depends only on the noise, so the population expectile score has mean zero. The positive design covariance and positive weights give a unique minimizer.

For these experiments, each run generates a block of independent standard Gaussian covariates followed by independent standard Gaussian noise. All schedules within a run use the same draws. The target for squared L³ error of 0.0001 corresponds to L³ error 0.01, or −2 after taking the base-10 logarithm.

- **Figure 1.** Seeds 13579–13678, ten coordinates, 100 runs and 19,999 updates. The [CSV](data/figure_01_curves.csv) starts with the initial state at zero. Its columns give the three norms and their base-10 logarithms. The right panel begins at update 1.
- **Figure 2.** Seeds 1235–1244 give 10 paths with 100 coordinates and coefficients 10, 20, …, 1000. The four rows of `l3_error` contain the control at β = 0.505 and the burn-in schedules at β = 0.6 (yellow), 0.55 (green) and 0.505 (pink). The burn-in schedules use a zero step at update 10,000. The array stores `(S/11)^(1/3)`.
- **Figure 3.** Seeds 1–99 give 99 paths with ten coordinates, coefficients 100, 200, …, 1000 and ω = 0.4. The rows of `l3_error` contain the constant, decreasing and mixture schedules. The array stores `(S/100)^(1/3)`.
- **Figures 4 and 5.** Seeds 1235–1334, 100 coordinates, coefficients 10, 20, …, 1000 and 250,000 updates. The array `l3_error` has shape (2, 4, 250001). The first axis selects ω = 0.2 or 0.4. The next selects the control at β = 0.505 followed by burn-in at 0.505, 0.55 and 0.6. The last axis starts at initialization. Decay after 10,000 updates uses the time elapsed since the switch.

To compute the empirical L³ error over the simulated paths, multiply the stored values by `(11/10)^(1/3)` in Figure 2 and `(100/99)^(1/3)` in Figure 3 before taking logarithms.

Figures 2–5, 10 and 12 use the gradient of the half-weighted squared loss, with residual r = aᵀx − b. The weight is ω for a negative residual and 1 − ω otherwise. Figure 2 uses ω = 0.5.

### Figures 6 and 8 · Mini-batches

The [R simulation](code/fig68.R) uses seed 1729, 250,000 observations, an intercept and 24 independent uniform covariates on [−1, 1]. The 25 generating coefficients all equal 0.2. Each path uses 25 shuffled epochs and batches of 500. Decay is indexed by epoch. Each schedule records squared Euclidean distance to its population minimizer along one path. For Figure 6 this is the generating vector. For Figure 8 the minimizing intercept is 0.2 + Φ⁻¹(0.75) ≈ 0.87449. The gradients in each batch are summed. The decreasing rate in epoch j is the base rate times j^(−0.505).

The [RDS matrix](data/fig68.rds) has 12,500 rows and 16 columns. Columns 1–8 correspond to least squares and 9–16 to asymmetric loss. Within each model the base rates are 0.001, 0.0005, 0.0001 and 0.00005, with fixed then decreasing rate in each pair. The binary file contains the same matrix in column order as little-endian doubles. The horizontal axis in both figures uses a logarithmic update scale. Figure 6 includes a reference line at 0.05². Each Figure 8 panel uses the full range of its two paths.

### Figure 7 · Gaussian mean

The [notebook](notebooks/Figure_07_Gaussian_Mean.ipynb) and [Python script](code/extra.py) implement the Gaussian mean experiment in Figure 7. For each run $r = 1, \ldots, 1000$, NumPy's `RandomState(r)` generates 1,000 independent observations from $N(0, 10^2)$. Within each run, all four SGD sequences start at $x_0 = 10$ and use the same observations. The constant learning rates are 0.5, 0.1, 0.05 and 0.01.

At each update $n$, we average the squared errors across the 1,000 runs for each learning rate, then take the natural logarithm. The left panel plots $\ln(\mathrm{MSE}_n)$ against $n$. The right panel plots the same values against $\ln n$. The [CSV](data/figure_07_curves.csv) stores the update number (`step`), the four mean squared errors (`mse_*`) and their natural logarithms (`ln_mse_*`).

Both the [left panel](figures/figure-7-left.png) and the [right panel](figures/figure-7-right.png) use $\ln(\mathrm{MSE})$ as the vertical coordinate.

### Figures 9, 10 and 12 · Squared errors

The NPZ field `historical` contains the values used to draw the curves. At index zero the statistic is the square of the sum of the coordinate errors. At later indices it is the mean of their squares. Figure 12 scales the sum over 100 runs by 1/101. The `per_coordinate_mse` field averages squared errors over coordinates and trials at every index, including initialization. The `order` and `trial_seeds` fields identify the schedules and seeds.

| Figure | Dimension | Start | Settings | Updates |
|---|---:|---|---|---:|
| 9 | 1 | 0 | Least squares, truth 1, β = 0.55, 100 runs | 99,999 |
| 10 | 10 | All zeros | ω = 0.4, β = 0.505, 99 runs | 9,999 |
| 12 | 10 | All tens | ω = 0.4, 100 runs | 249,999 |

Figures 10 and 12 use coefficients 0.1, 0.2, …, 1. In Figure 12 the burn-in arms use 0.01 through update 9,999 and 0.01 × k^(−β) from update 10,000, with k the global update index. The control decays from the first update.

### Figure 11 · Running mean along a path

The [base R script](code/Figure_11_Expectile_Regression.R) uses seed 779 for a scalar experiment with ω = 0.3. At index n it averages the squared errors of the first n states on a single path, including the initial state at index 1. There are 9,999 updates. The curve labeled “New” uses the mixture schedule. The left panel takes natural logs of both the index and running mean. The right uses the untransformed index.

### Figure 13 · Burn-in and initial steps

R generates the draws and permutations with seed 1729. Each of 100 trials uses 20,000 observations, two epochs, ten coefficients including an intercept, and a zero generating vector. The panels use burn-ins of 1,416 and 2,832 updates, and initial rates 0.005, 0.01 and 0.02. Figures 12 and 13 include β = 1 as a boundary comparison.

The [NPZ](data/fig13.npz) stores a 42 × 40,000 array named `mse`. Each row contains the mean squared Euclidean distance to the population minimizer over 100 trials for a single setting. The plot shows the natural log of this mean. Each trial starts with all coordinates equal to 100/√10 and uses two successive shuffles. The rate is constant during burn-in and equals 0.01 k^(−β) afterwards, with k counting updates from the start of the trial. The plot shows the 36 settings with positive burn-in. The array also contains six controls without burn-in. The OLS target is zero. The asymmetric model has target intercept Φ⁻¹(0.75) and zero slopes.

The fields `asymmetric`, `initial_step`, `beta`, `burn_in`, `weight_ratio` and `target_intercept` describe each row. In `trial_endpoints`, rows index trials and columns index settings. The following example verifies the final means and computes Monte Carlo standard errors.

~~~python
import numpy as np

with np.load("data/fig13.npz") as d:
    final = d["trial_endpoints"]
    np.testing.assert_allclose(d["mse"][:, -1], final.mean(axis=0))
    mcse = final.std(axis=0, ddof=1) / np.sqrt(len(final))
    for j in np.flatnonzero(d["burn_in"] > 0):
        print(j+1, d["initial_step"][j], d["beta"][j], d["burn_in"][j],
              d["mse"][j, -1], mcse[j])
~~~

### Intercept convention for Figures 8 and 13

For residual r = aᵀx − b, the asymmetric loss used by these two experiments equals w r² for r < 0 and r² otherwise, where w = 1 + q / (φ(q) − 0.25q) ≈ 5.52210 and q = Φ⁻¹(0.75). Normalizing the weights gives the expectile level ω = w / (1 + w) ≈ 0.846675, corresponding to the 75th percentile under standard Gaussian noise. The loss is 2(1 + w) times the normalized half-weighted loss at this level. The reported steps multiply the raw loss gradient. The population minimizer has the generating slopes and an intercept equal to the generating intercept plus q.

## Verification

The [launcher](run.py) verifies the reference files against [SHA256SUMS.txt](SHA256SUMS.txt) and selects the package versions for each experiment. The default run uses saved numerical arrays except for the short Figure 11 script, which always runs. With `--rerun` the scripts regenerate the simulated data before checking them against the stored arrays.

| Figures | Check |
|---|---|
| 1–5, 7 | Compare every RGB pixel of each generated PNG with the corresponding reference PNG in `figures/`. |
| 6, 8 | Check exact agreement between the RDS and binary arrays and check image dimensions. Reruns compare all 16 paths to the saved values. Figure 6 also includes a plot-area comparison on Windows. |
| 9, 10, 12 | Align the frames and compare RGB pixels in the plotting region outside the legend masks. |
| 11 | Compare the R path and curve tables and measure the distance from sampled reference pixels to the corresponding line segments. |
| 13 | Validate the intercepts, weights, 36 unique plotted schedules, PNG size and 42 final means against trial-level observations. Reruns compare every stored array, including all 4,200 trial endpoints. |

The reference environment uses Python 3.12 and R 4.5.1 on Windows. Figures 8 and 13 were also tested on macOS with R 4.3.3, ragg 1.3.0, Python 3.11.7, NumPy 1.26.4, Numba 0.59.0, Matplotlib 3.8.0 and Pillow 10.2.0. For Figures 6, 8 and 13, the numerical comparisons use relative tolerance `1e-10` and absolute tolerance `1e-12` when rerunning the simulations.

Figures 6, 8 and 11 need R to draw the panels. Figure 13 needs R for a full simulation and uses about 832 MB of temporary space for the draws. Fonts and graphics libraries can affect image rendering. The notebooks are optional and use NumPy, Matplotlib and IPython. Run them from the notebooks directory to keep their exports separate from the reference data.
