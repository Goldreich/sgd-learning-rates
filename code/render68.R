# Render the original panel labels, scales and colors for Figures 6 and 8.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
e <- readRDS(file.path(args[1], "fig68.rds"))
vals <- readBin(file.path(args[1], "fig68.bin"), "double",
                n = length(e) + 1L, endian = "little")
stopifnot(identical(dim(e), c(12500L, 16L)), all(is.finite(e)),
          identical(as.double(e), vals))

device <- if (.Platform$OS.type == "windows") {
  "windows"
} else if (capabilities("cairo")) {
  "cairo"
} else {
  getOption("bitmapType")
}
dir.create(args[2], recursive = TRUE, showWarnings = FALSE)
for (j in 1:8) {
  panel <- (j - 1) %% 4 + 1
  number <- if (j <= 4) 6 else 8
  rate <- c("0.001", "0.0005", "0.0001", "0.00005")[panel]
  top <- if (j <= 4) 0.5 else 1
  title <- paste0(if (j > 4) "75th expectile, " else "", "Base rate is ", rate)
  filename <- sprintf("figure-%d-%d.png", number, panel)
  png(file.path(args[2], filename), width = 700, height = 432,
      res = 96, type = device)
  plot(e[, 2*j - 1], type = "l", col = "black", ylim = c(0, top),
       log = "x", xlab = "Iterations", ylab = "MSE", main = title)
  lines(e[, 2*j], col = "green")
  legend(x = 225, y = top - 0.01,
         legend = c("Fixed learning rate", "Decreasing learning rate"),
         col = c("black", "green"), lty = 1, cex = 1)
  # This height reproduces the line in the original raster to its resolution.
  abline(a = 0.05^2, b = 0, col = "red")
  dev.off()
}
