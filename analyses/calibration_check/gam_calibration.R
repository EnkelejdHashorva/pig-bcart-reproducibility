# Rscript gam_calibration.R freMTPL2freq.csv pigbcart-archive gam_cells.csv
# These are the full-portfolio fits from ../gam/benchmark_gam.R.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L)
library(mgcv)
library(digest)
data <- read.csv(args[1], stringsAsFactors = FALSE)
data$IDpol <- as.integer(as.numeric(data$IDpol))
data$ClaimNb[is.na(data$ClaimNb)] <- 0
data$ClaimNb <- pmin(data$ClaimNb, 4L)
data$Exposure <- pmin(data$Exposure, 1)
data <- subset(data, is.finite(Exposure) & Exposure > 0)
data$VehAge <- pmin(data$VehAge, 20)
data$DrivAge <- pmin(data$DrivAge, 90)
data$BonusMalus <- pmin(data$BonusMalus, 150)
data$logDensity <- log(data$Density)
form <- ClaimNb ~ offset(log(Exposure)) + Area + VehPower + VehBrand + VehGas + Region +
  s(VehAge, bs = "cr", k = 8) + s(DrivAge, bs = "cr", k = 10) +
  s(BonusMalus, bs = "cr", k = 8) + s(logDensity, bs = "cr", k = 8)
splits <- file.path(args[2], "splits")
refs <- read.csv(file.path(splits, "split_fingerprints.csv"))
id_hash <- function(x) digest(paste0(paste(x, collapse="\n"), "\n"),
                              algo="sha256", serialize=FALSE)
rows <- list()
for (split in 1:3) {
  tag <- paste0("r", split)
  ref <- refs[refs$tag == tag & refs$subset == "all", ]
  index <- read.csv(file.path(splits, paste0("split_", tag, "_test_rows.csv.gz")))$test_row
  stopifnot(nrow(ref) == 1L, !anyDuplicated(index), length(index) == ref$n_test,
            id_hash(data$IDpol) == ref$prepared_idpol_sha256,
            id_hash(data$IDpol[index]) == ref$test_idpol_sha256)
  train <- data[-index, ]
  test <- data[index, ]
  for (name in c("Area", "VehPower", "VehBrand", "VehGas", "Region")) {
    train[[name]] <- factor(train[[name]])
    test[[name]] <- factor(test[[name]], levels=levels(train[[name]]))
    stopifnot(!anyNA(test[[name]]))
  }
  for (model in c("poisson_gam", "nb_gam")) {
    law <- if (model == "poisson_gam") poisson() else nb()
    set.seed(3741)
    fit <- bam(form, data=train, family=law, method="fREML", discrete=TRUE,
               nthreads=1, na.action=na.fail)
    stopifnot(isTRUE(fit$converged))
    mu <- as.numeric(predict(fit, newdata=test, type="response"))
    for (r in 1:2) {
      chosen <- test$ClaimNb %in% c(r, r+1L)
      rate <- mu[chosen]
      odds <- rate/(r+1)
      if (model == "nb_gam") {
        shape <- fit$family$getTheta(TRUE)
        odds <- odds * (shape+r)/(rate+shape)
      }
      q <- odds/(1+odds)
      rows[[length(rows)+1L]] <- data.frame(
        split=split, lower=r, eligible=sum(chosen), observed=sum(test$ClaimNb==r+1L),
        model=model, expected=sum(q), fixed_fit_sd=sqrt(sum(q*(1-q))))
    }
  }
}
write.csv(do.call(rbind, rows), args[3], row.names=FALSE)
