# Simulate the 16 shuffled paths in Figures 6 and 8 using base R.
args <- commandArgs(trailingOnly = TRUE)
beta <- if (length(args)) as.numeric(args[1]) else 0.505
out <- if (length(args) > 1) args[2] else "."
dir.create(out, recursive = TRUE, showWarnings = FALSE)

set.seed(1729L, "Mersenne-Twister", "Inversion", "Rejection")
n <- 250000L
epochs <- 25L
d <- 25L
batch <- 500L
X <- cbind(rep(1, n), replicate(d - 1, runif(n, -1, 1)))
theta <- rep(1 / sqrt(d), d)
y <- drop(X %*% theta) + rnorm(n)

# The historical weight ratio targets the Gaussian 75th percentile.
q <- qnorm(0.75)
w <- 1 + q / (dnorm(q) - 0.25 * q)
rates <- c(0.001, 0.0005, 0.0001, 0.00005)
errors <- matrix(0, nrow = epochs * (n / batch), ncol = 16)

# Columns 1 to 8 are OLS and 9 to 16 use the asymmetric loss.
# Each pair gives the fixed rate followed by the epoch-based decreasing rate.
for (j in seq_len(ncol(errors))) {
  # Gaussian errors shift the minimizing intercept only for Figure 8.
  # The update and the data-generating vector are unchanged.
  target <- theta
  if (j > 8) target[1L] <- theta[1L] + q
  ix <- seq_len(n)
  b <- rep(0, d)
  eta <- rates[((j - 1) %/% 2) %% 4 + 1]
  exponent <- if (j %% 2 == 0) beta else 0
  t <- 0L
  for (k in seq_len(epochs)) {
    # Each epoch shuffles the permutation used in the preceding epoch.
    ix <- ix[sample(n)]
    gain <- eta * k^(-exponent)
    for (i in seq.int(1L, n, batch)) {
      sel <- ix[i:(i + batch - 1)]
      a <- X[sel, , drop = FALSE]
      r <- y[sel] - a %*% b
      if (j > 8) r <- ifelse(r > 0, w, 1) * r
      b <- b - gain * (-2 * crossprod(a, r))
      t <- t + 1L
      errors[t, j] <- sum((b - target)^2)
    }
  }
  cat("Completed path", j, "of 16\n")
}
saveRDS(errors, file.path(out, "fig68.rds"))
writeBin(as.double(errors), file.path(out, "fig68.bin"), endian = "little")
