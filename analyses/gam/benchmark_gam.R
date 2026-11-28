# Usage: Rscript benchmark_gam.R freMTPL2freq.csv path/to/pigbcart-archive output_dir
# Requires mgcv and digest. Never regenerates the held-out partitions.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L)
csv <- args[1]
archive <- args[2]
out <- args[3]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
library(mgcv)
library(digest)
raw <- read.csv(csv, stringsAsFactors = FALSE)
raw$IDpol <- as.integer(as.numeric(raw$IDpol))
raw$ClaimNb[is.na(raw$ClaimNb)] <- 0
raw$ClaimNb <- pmin(raw$ClaimNb, 4L)
raw$Exposure <- pmin(raw$Exposure, 1)
raw <- subset(raw, is.finite(Exposure) & Exposure > 0)
raw$VehAge <- pmin(raw$VehAge, 20)
raw$DrivAge <- pmin(raw$DrivAge, 90)
raw$BonusMalus <- pmin(raw$BonusMalus, 150)
raw$logDensity <- log(raw$Density)
factors <- c("Area", "VehPower", "VehBrand", "VehGas", "Region")
stopifnot(all(complete.cases(raw)), all(raw$Exposure > 0), all(is.finite(raw$logDensity)))
form <- ClaimNb ~ offset(log(Exposure)) + Area + VehPower + VehBrand + VehGas + Region +
  s(VehAge, bs = "cr", k = 8) + s(DrivAge, bs = "cr", k = 10) +
  s(BonusMalus, bs = "cr", k = 8) + s(logDensity, bs = "cr", k = 8)
splits <- file.path(archive, "splits")
refs <- read.csv(file.path(splits, "split_fingerprints.csv"))
hash_id <- function(id) digest(paste0(paste(id, collapse = "\n"), "\n"),
                               algo = "sha256", serialize = FALSE)
scores <- list()
comp <- list()
for (i in seq_len(nrow(refs))) {
  ref <- refs[i, ]
  tag <- ref$tag
  dat <- if (ref$subset == "all") raw else subset(raw, Exposure >= 0.999)
  idx_file <- file.path(splits, paste0("split_", tag, "_test_rows.csv.gz"))
  idx <- read.csv(idx_file)$test_row
  stopifnot(length(idx) == ref$n_test, !anyDuplicated(idx),
            all(idx >= 1L & idx <= nrow(dat)), nrow(dat) == ref$n_rows,
            hash_id(dat$IDpol) == ref$prepared_idpol_sha256,
            hash_id(dat$IDpol[idx]) == ref$test_idpol_sha256)
  train <- dat[-idx, ]
  test <- dat[idx, ]
  stopifnot(sum(test$ClaimNb) == ref$test_claims,
            abs(sum(test$Exposure) - ref$test_exposure) <= 1e-6)
  for (name in factors) {
    train[[name]] <- factor(train[[name]])
    test[[name]] <- factor(test[[name]], levels = levels(train[[name]]))
    stopifnot(!anyNA(test[[name]]))
  }
  arch_scores <- read.csv(file.path(archive, "results", paste0("results_data_v5_", tag, ".csv")))
  for (kind in c("Poisson", "NB")) {
    message("Fitting ", tag, " ", kind)
    nb_initial <- Sys.getenv("GAM_NB_INITIAL", "")
    family <- if (kind == "Poisson") {
      poisson()
    } else if (nzchar(nb_initial)) {
      start <- as.numeric(nb_initial)
      stopifnot(is.finite(start), start > 0)
      nb(theta = -start) # A negative theta in mgcv specifies a starting value.
    } else {
      nb()
    }
    set.seed(3741) # fix any subsampling in the discrete fitting algorithm
    fit_warnings <- character()
    fit <- withCallingHandlers(
      bam(form, data = train, family = family, method = "fREML",
          discrete = TRUE, nthreads = 1, na.action = na.fail),
      warning = function(w) {
        fit_warnings <<- c(fit_warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    )
    stopifnot(isTRUE(fit$converged), all(is.finite(coef(fit))))
    mu <- as.numeric(predict(fit, newdata = test, type = "response"))
    stopifnot(all(is.finite(mu) & mu > 0))
    y <- test$ClaimNb
    shape <- if (kind == "NB") fit$family$getTheta(TRUE) else NA_real_
    pmf <- if (kind == "NB") {
      function(k, log = FALSE) dnbinom(k, size = shape, mu = mu, log = log)
    } else {
      function(k, log = FALSE) dpois(k, lambda = mu, log = log)
    }
    log_prob <- pmf(y, log = TRUE)
    score <- -mean(log_prob)
    # Optional per-policy output for pairing to the original tree log predictions.
    point_dir <- Sys.getenv("GAM_POINTWISE_DIR", "")
    if (nzchar(point_dir)) {
      dir.create(point_dir, recursive = TRUE, showWarnings = FALSE)
      file <- gzfile(file.path(point_dir, paste0(tag, "_", kind, ".csv.gz")), "wt")
      write.csv(data.frame(row = idx, count = y, exposure = test$Exposure,
                           log_prob = log_prob), file, row.names = FALSE)
      close(file)
    }
    p3plus <- if (kind == "NB") {
      pnbinom(2, size = shape, mu = mu, lower.tail = FALSE)
    } else {
      ppois(2, lambda = mu, lower.tail = FALSE)
    }
    scores[[length(scores) + 1L]] <- data.frame(
      tag = tag, model = paste0(kind, "-GAM"), n_train = nrow(train), n_test = nrow(test),
      test_claims = sum(y), test_exposure = sum(test$Exposure), nll = score,
      train_edf = sum(fit$edf), train_nb_shape = shape,
      fit_warnings = paste(unique(fit_warnings), collapse = " / "),
      test_expected_claims = sum(mu),
      test_obs0 = sum(y == 0), test_obs1 = sum(y == 1), test_obs2 = sum(y == 2),
      test_obs3plus = sum(y >= 3), test_exp0 = sum(pmf(0)), test_exp1 = sum(pmf(1)),
      test_exp2 = sum(pmf(2)), test_exp3plus = sum(p3plus),
      prepared_idpol_sha256 = ref$prepared_idpol_sha256,
      test_idpol_sha256 = ref$test_idpol_sha256)
    for (j in seq_len(nrow(arch_scores))) {
      tree <- arch_scores[j, ]
      comp[[length(comp) + 1L]] <- data.frame(
        tag = tag, gam = paste0(kind, "-GAM"), tree = tree$model, gam_nll = score,
        tree_selected_nll = tree$nll_pp, tree_common_nll = tree$nll_pp_common,
        gam_minus_tree_selected_nll = score - tree$nll_pp)
    }
    write.csv(do.call(rbind, scores), file.path(out, "gam_scores.csv"), row.names = FALSE)
    write.csv(do.call(rbind, comp), file.path(out, "gam_tree_comparisons.csv"), row.names = FALSE)
  }
}
capture.output(sessionInfo(), file = file.path(out, "gam_session.txt"))
