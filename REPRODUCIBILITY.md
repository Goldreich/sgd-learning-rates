# Reproduction notes

This repository preserves the computations behind the [figure index](README.md#figure-index). The saved data are numerical simulation outputs. Images serve as comparison targets. Some of the original trial logs and scripts were unavailable, so agreement with a plotted curve establishes agreement at the resolution of that plot. It cannot uniquely identify the original run.

## Data and conventions

### Figures 1–5 · Third-moment error

The empirical error is the cube root of the average cubed Euclidean distance from the generating coefficient vector. In the Gaussian designs without an intercept, the covariate has mean zero and is independent of the noise. At the generating vector the residual depends only on the noise, so the population expectile score has mean zero. The positive design covariance and positive weights give a unique minimizer.

For these experiments, each run generates a block of independent standard Gaussian covariates followed by independent standard Gaussian noise. All schedules within a run use the same draws. The target for squared L³ error of 0.0001 corresponds to L³ error 0.01, or −2 after taking the base-10 logarithm.

- **Figure 1.** Seeds 13579–13678, ten coordinates, 100 runs and 19,999 updates. The [CSV](data/figure_01_curves.csv) starts with the initial state at zero. Its columns give the three norms and their base-10 logarithms. The right panel begins at update 1.
- **Figure 2.** Seeds 1235–1244, 100 coordinates and coefficients 10, 20, …, 1000. The historical calculation includes a zero row, so the sum over ten runs is divided by eleven before the cube root. Burn-in update 10,000 leaves the iterate unchanged. The rows of `l3_error` give the control at β = 0.505 followed by burn-in at 0.6, 0.55 and 0.505. The original legend reverses two labels. **Pink uses 0.505 and green uses 0.55.**
- **Figure 3.** Seeds 1–99, ten coordinates, coefficients 100, 200, …, 1000 and ω = 0.4. A zero row gives a divisor of 100 for 99 paths. The rows of `l3_error` give the constant, decreasing and mixture schedules.
- **Figures 4 and 5.** Seeds 1235–1334, 100 coordinates, coefficients 10, 20, …, 1000 and 250,000 updates. The array `l3_error` has shape (2, 4, 250001). The first axis selects ω = 0.2 or 0.4. The next selects the control at β = 0.505 followed by burn-in at 0.505, 0.55 and 0.6. The last axis starts at initialization. Decay after 10,000 updates uses the time elapsed since the switch.

To obtain norms averaged over the actual trials in Figures 2 and 3, multiply the stored norms by (11/10)^(1/3) and (100/99)^(1/3), respectively. The renderer uses the historical values.

The updates in Figure 2 use half the usual least-squares gradient for the loss r²/2. Figures 3–5, 10 and 12 use the gradient of the half-weighted squared loss, with residual r = aᵀx − b. The weight is ω for a negative residual and 1 − ω otherwise. These conventions matter when comparing nominal step sizes.

### Figures 6 and 8 · Mini-batches

The [R simulation](code/fig68.R) uses seed 1729, 250,000 observations, an intercept and 24 independent uniform covariates on [−1, 1]. The 25 generating coefficients all equal 0.2. Each path uses 25 shuffled epochs and batches of 500. Decay is indexed by epoch. The recorded quantity is the squared Euclidean distance to the generator along one path per schedule.

The [RDS matrix](data/fig68.rds) has 12,500 rows and 16 columns. Columns 1–8 correspond to least squares and 9–16 to asymmetric loss. Within each model the base rates are 0.001, 0.0005, 0.0001 and 0.00005, with fixed then decreasing rate in each pair. The binary file contains the same matrix in column order as little-endian doubles. The full values include points beyond the plotted range. The reference line at 0.05² reproduces the observed line position to plotting precision.

### Figure 7 · Gaussian mean

The [notebook](notebooks/Figure_07_Gaussian_Mean.ipynb) uses new seeds 1–1000 for 1,000 runs of 1,000 observations. Each run starts at 10, with population mean zero and standard deviation 10. Both panels take the natural log **after** averaging squared errors across runs, even though the right axis label suggests the reverse. The reference panels in this repository show this reconstruction. Individual fluctuations differ from the original figure.

### Figures 9, 10 and 12 · Squared errors

The NPZ key `historical` reproduces the displayed curves. The `order` and `trial_seeds` fields give the schedule order and random seeds. Index zero stores the initial state. The historical statistic at that index squares the sum of the coordinate errors. Later indices use their mean square. The `per_coordinate_mse` field uses a consistent mean square throughout and divides by the number of trials.

| Figure | Dimension | Start | Settings | Updates |
|---|---:|---|---|---:|
| 9 | 1 | 0 | Least squares, truth 1, β = 0.55, 100 runs | 99,999 |
| 10 | 10 | All zeros | ω = 0.4, β = 0.505, 99 runs | 9,999 |
| 12 | 10 | All tens | ω = 0.4, 100 runs, historical divisor 101 | 249,999 |

Figures 10 and 12 use coefficients 0.1, 0.2, …, 1. In Figure 12 the burn-in arms use 0.01 through update 9,999 and 0.01 × k^(−β) from update 10,000, with k the global update index. The control decays from the first update.

### Figure 11 · Running mean along a path

The [base R script](code/Figure_11_Expectile_Regression.R) uses seed 779 to reconstruct a scalar experiment with ω = 0.3. At index n it averages the squared errors of the first n states on a single path, including the initial state at index 1. There are 9,999 updates. The curve labeled “New” uses the mixture schedule. The left panel takes natural logs of both the index and running mean. The right uses the untransformed index.

### Figure 13 · Burn-in and initial steps

R generates the draws and permutations with seed 1729. Each of 100 trials uses 20,000 observations, two epochs, ten coefficients including an intercept, and a zero generating vector. The panels use burn-ins of 1,416 and 2,832 updates, and initial rates 0.005, 0.01 and 0.02. Figures 12 and 13 include β = 1 as a boundary comparison.

The [NPZ](data/fig13.npz) contains 42 rows of 40,000 values under `historical`. There are 36 displayed series and six additional settings that preserve the random draw order. The [schedule constructor](code/fig13.py) gives the exact row order. The original running-average calculation for rows 39–42 used the means of rows 29–32. These correspond to the asymmetric regression at initial step 0.02 and β = 0.75 or 0.505. The four separately averaged series in `independent` reverse the ordering of these exponents at the final step for both burn-ins. For an analysis using independent averages, work on a copy.

```python
import numpy as np

with np.load("data/fig13.npz") as data:
    curves = data["historical"].copy()
    curves[38:42] = data["independent"]
```

### Intercept convention for Figures 8 and 13

The asymmetric R models include an intercept and use a weight ratio w = 1 + q / (φ(q) − 0.25q), where q = Φ⁻¹(0.75) for a standard normal variable. This targets the Gaussian 75th percentile through an asymmetric squared loss. The normalized expectile weight is w / (1 + w) ≈ 0.846675. The optimal intercept shifts by q ≈ 0.67449. The plotted squared distance uses the unshifted generating vector, so it equals q² ≈ 0.45494 at the population optimum. This reference also applies to the four independently averaged rows above.

## Verification

The [launcher](run.py) verifies the reference files against [SHA256SUMS.txt](SHA256SUMS.txt) and selects the package versions for each experiment. The default run uses saved numerical arrays except for the short Figure 11 script, which always runs. With `--rerun` the scripts regenerate the simulated data before checking them against the stored arrays.

| Figures | Check |
|---|---|
| 1–5, 7 | Every RGB pixel of each rendered PNG is compared with its reference. For Figure 7 the reference is the new simulation. |
| 6, 8 | Compare the RDS and binary arrays. On Windows also compare the pixels inside all eight plot frames. Other graphics devices can differ in rasterization. |
| 9, 10, 12 | Align the frames and compare RGB pixels in the plotting region outside the legend masks. |
| 11 | Compare the R path and curve tables and measure the distance from sampled reference pixels to the corresponding line segments. |
| 13 | Measure the distances of visible curve pixels to their simulated lines. The run writes a CSV by curve and a separate Matplotlib rendering of the six panels. |

The reference environment uses Python 3.12 and R 4.5.1 on Windows. Figures 6, 8 and 11 need R to draw the panels. Figure 13 also needs R for a full simulation and uses about 832 MB of temporary space for the draws. Fonts and graphics libraries can affect image checks. The notebooks are optional and use NumPy, Matplotlib and IPython. Run them from the notebooks directory to keep their exports separate from the reference data.
