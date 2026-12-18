# Generate the data and chained permutations for all 42 settings in Figure 13.
# The six unplotted settings consume random draws and preserve the sequence.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
f <- file(args[1], "wb")
set.seed(1729L, "Mersenne-Twister", "Inversion", "Rejection")
n <- 20000L
d <- 10L
q <- qnorm(0.75)
w <- 1 + q / (dnorm(q) - 0.25 * q)
# Header for fig13.py: weight ratio and minimizing intercept shift.
writeBin(c(w, q), f)
for (k in 1:100) {
  X <- cbind(rep(1, n), replicate(d - 1, rnorm(n)))
  y <- drop(X %*% rep(0, d)) + rnorm(n)
  writeBin(as.double(t(X)), f)
  writeBin(y, f)
  for (j in 1:42) {
    ix <- sample(n)
    ix2 <- ix[sample(n)]
    writeBin(c(ix, ix2) - 1L, f)
  }
}
close(f)
