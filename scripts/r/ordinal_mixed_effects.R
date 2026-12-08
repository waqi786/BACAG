# Ordinal mixed-effects model for the BACAG human study (5-point Likert ratings).
#
# Status: written but NOT run in this repository, because R is not installed on the build machine.
# Run it once on a machine with R >= 4.2 and install.packages(c("ordinal", "readr", "dplyr")) first.
#
# Model: cumulative link mixed model with a fixed effect for condition and random intercepts for
# rater and brand. Prompt is a random intercept as well, because prompts are repeated across conditions.
#
# Usage:
#   Rscript /home/claude/bacag/scripts/r/ordinal_mixed_effects.R /path/to/ratings.csv /path/to/output.txt BACAG-joint

suppressPackageStartupMessages({
  library(ordinal)
  library(readr)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("usage: Rscript ordinal_mixed_effects.R ratings.csv output.txt reference_condition")
}
ratings_path <- args[1]
output_path <- args[2]
reference <- args[3]

ratings <- read_csv(ratings_path, show_col_types = FALSE) %>%
  mutate(
    rating = factor(rating, levels = 1:5, ordered = TRUE),
    condition = relevel(factor(condition), ref = reference),
    rater_id = factor(rater_id),
    brand_id = factor(brand_id),
    prompt_id = factor(prompt_id)
  )

if (any(is.na(ratings$rating))) {
  stop("ratings must be integers 1 to 5")
}

model <- clmm(
  rating ~ condition + (1 | rater_id) + (1 | brand_id) + (1 | prompt_id),
  data = ratings,
  link = "logit",
  Hess = TRUE
)

sink(output_path)
cat("Ordinal cumulative link mixed model (logit)\n")
cat("Reference condition:", reference, "\n\n")
print(summary(model))
cat("\nLog-likelihood:", as.numeric(logLik(model)), "\n")
sink()
cat("wrote", output_path, "\n")
