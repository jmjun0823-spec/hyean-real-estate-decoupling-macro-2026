#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
mc_csv_path <- ifelse(length(args) >= 1, args[1], "outputs/mc_decoupling_paths.csv")
out_txt_path <- ifelse(length(args) >= 2, args[2], "outputs/decoupling_r_summary.txt")

if (!file.exists(mc_csv_path)) {
  stop(paste("Input CSV not found:", mc_csv_path))
}

path_df <- read.csv(mc_csv_path)
t_res <- t.test(path_df$decoupling_pct, mu = 0)
fit <- lm(decoupling_pct ~ inversion_spread + dsr_intensity + jeonse_ratio, data = path_df)

sink(out_txt_path)
cat("=== R Cross-Validation: Real Estate Decoupling & Wolse-fication (3.25% Base Rate) ===\n")
cat(sprintf(
  "Paths: %d | Mean Decoupling Spread: +%.4f%%p | t-stat: %.4f | p-value: %.3e\n\n",
  nrow(path_df),
  mean(path_df$decoupling_pct),
  t_res$statistic,
  t_res$p.value
))
print(summary(fit))
sink()

cat(sprintf("Saved R cross-validation summary to %s\n", out_txt_path))
