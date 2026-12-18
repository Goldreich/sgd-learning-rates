# Figure 11. Scalar expectile regression
# Designing Optimal Learning Rates for SGD
# Theoretical Guarantees for Burn-in and Decaying Schedules
#
# Run in a writable directory with base R (tested with R 4.3.3).
# Rscript --vanilla Figure_11_Expectile_Regression.R
#
# The script generates the observations, writes two CSV files to data/
# and draws both panels in Figures/. It requires no input files.

# 1. Generate a common Gaussian sample for the three schedules.
set.seed(779L, kind = "Mersenne-Twister", normal.kind = "Inversion")

N <- 10000L
x_star <- 1
x0 <- 0
omega <- 0.3
gamma <- 0.1
beta <- 0.505

# The draw order determines the sample. Draw all covariates before the
# noise terms. The initial state occupies row 1, leaving N - 1 updates.
a <- rnorm(N)
xi <- rnorm(N)
b <- a * x_star + xi

# 2. Fit the scalar expectile model by stochastic gradient descent.
# At update t, the new estimate has plotted index n = t + 1.
n <- seq_len(N)
rates <- cbind(
    mixture = gamma * n^(-beta),
    constant = rep(gamma, N),
    decreasing = n^(-beta)
)

x <- matrix(x0, nrow = N, ncol = ncol(rates),
            dimnames = list(NULL, colnames(rates)))
updates <- seq_len(N - 1L)
for (t in updates) {
    residual <- a[t] * x[t, ] - b[t]
    weight <- ifelse(residual > 0, 1 - omega, omega)
    x[t + 1L, ] <- x[t, ] - 2 * rates[t + 1L, ] * a[t] * residual * weight
}

# 3. Average the squared errors along each trajectory, including x0.
# Row n contains the mean over the first n stored estimates.
running_mse <- apply((x - x_star)^2, 2L, cumsum) / n
stopifnot(all(is.finite(running_mse)), all(running_mse > 0))

path <- data.frame(
    update = updates,
    a = a[updates],
    xi = xi[updates],
    b = b[updates],
    x_mixture = x[-1L, "mixture"],
    x_constant = x[-1L, "constant"],
    x_decreasing = x[-1L, "decreasing"]
)
curves <- data.frame(n = n, running_mse, log(running_mse))
names(curves) <- c("n", paste0("mse_", colnames(x)), paste0("ln_mse_", colnames(x)))

dir.create("data", showWarnings = FALSE)
write.csv(path, file.path("data", "figure_11_path.csv"), row.names = FALSE)
write.csv(curves, file.path("data", "figure_11_curves.csv"), row.names = FALSE)

# 4. Draw the two panels from the same simulated curves.
# The legend identifies the mixture schedule as "New".
draw_panel <- function(curves, log_time) {
    filename <- if (log_time) "MSE_expectile_loglog.png" else "MSE_expectile_log.png"
    png(file.path("Figures", filename), width = 1230, height = 952, res = 192)
    on.exit(dev.off())

    time <- if (log_time) log(curves$n) else curves$n
    plot(time, curves$ln_mse_mixture, type = "l", col = "red",
         xlab = if (log_time) "log(N) steps" else "N steps",
         ylab = "log(MSE)", main = "MSE Convergence")
    lines(time, curves$ln_mse_constant, col = "blue")
    lines(time, curves$ln_mse_decreasing, col = "black")
    legend("topright", legend = c("New", "Constant", "Decreasing"),
           col = c("red", "blue", "black"), lty = 1)
}

dir.create("Figures", showWarnings = FALSE)
draw_panel(curves, log_time = TRUE)
draw_panel(curves, log_time = FALSE)
