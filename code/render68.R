# Figure 6 retains its original display. Figure 8 shows the full squared distance
# to the population minimizer on a single shuffled path per schedule.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
e <- readRDS(file.path(args[1], "fig68.rds"))
vals <- readBin(file.path(args[1], "fig68.bin"), "double",
                n = length(e) + 1L, endian = "little")
stopifnot(identical(dim(e), c(12500L, 16L)), all(is.finite(e)), all(e >= 0),
          identical(as.double(e), vals))

dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
device <- if (.Platform$OS.type == "windows") "windows" else getOption("bitmapType")
# Use a headless device on macOS when available. Base R remains sufficient.
open_png <- function(path, width, height, res) {
  if (Sys.info()[["sysname"]] == "Darwin" && requireNamespace("ragg", quietly = TRUE)) {
    ragg::agg_png(path, width = width, height = height, res = res,
                  units = "px", background = "white", pointsize = 12)
  } else {
    png(path, width = width, height = height, res = res, type = device)
  }
}

rates <- c("0.001", "0.0005", "0.0001", "0.00005")
for (panel in 1:4) {
  path <- file.path(args[2], sprintf("figure-6-%d.png", panel))
  open_png(path, 700, 432, 96)
  plot(e[, 2*panel - 1], type = "l", col = "black", ylim = c(0, 0.5),
       log = "x", xlab = "Iterations", ylab = "MSE",
       main = paste0("Base rate is ", rates[panel]))
  lines(e[, 2*panel], col = "green")
  legend(x = 225, y = 0.49,
         legend = c("Fixed learning rate", "Decreasing learning rate"),
         col = c("black", "green"), lty = 1, cex = 1)
  abline(a = 0.05^2, b = 0, col = "red")
  dev.off()
}

for (panel in 1:4) {
  y <- e[, 8L + 2L * panel - c(1L, 0L)]
  k <- seq_len(nrow(y))
  path <- file.path(args[2], sprintf("figure-8-%d.png", panel))
  open_png(path, 2040, 1260, 300)
  par(mar = c(3.5, 4.3, 2.65, 0.85), mgp = c(2.35, 0.64, 0),
      tcl = -0.25, las = 1, family = "sans", col.axis = "#26394A",
      col.lab = "#152838", fg = "#314658")
  plot(k, y[, 1], log = "x", type = "n", ylim = c(0, max(y)*1.04),
       xlab = "Mini-batch update", ylab = "Squared distance", bty = "n")
  abline(h = axTicks(2), v = 10^(0:4), col = "#E1E7EB")
  colours <- c("#171717", "#008659")
  for (i in 1:2) lines(k, y[, i], col = colours[i], lwd = 0.9)
  box(col = "#647383")
  u <- par("usr")
  legend(10^mean(u[1:2]), u[4] + 0.024*diff(u[3:4]), xjust = 0.5, yjust = 0,
         xpd = NA, bty = "n", legend = c("Fixed rate", "Decreasing rate"),
         col = colours, lty = 1, lwd = 2.4, ncol = 2, seg.len = 2.1)
  dev.off()
}
