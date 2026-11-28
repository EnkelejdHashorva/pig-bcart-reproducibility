# Calibration among policies with adjacent claim counts

`calibration_summary.csv` gives the forecasts underlying the manuscript table to eight decimal places on the original three full-portfolio test splits of freMTPL2freq. Each split contains 67,799 policies. The three test sets overlap. Read each split separately.

The column `lower` identifies the smaller count r. Among held-out policies with r or r+1 observed claims, `eligible` is the number in the group and `observed` is the number with r+1 claims. Each model entry is the sum over eligible policies of p(r+1) / [p(r) + p(r+1)], using that policy's covariates and exposure. Counts above the original cap of four cannot enter these groups. These are conditional checks of the original held-out count predictions.

The Poisson and NB GAMs use identical smooths and categorical effects with a log-exposure offset. Both train only on the training rows identified by the archived split. Their full specification, numerical diagnostics and software versions are in `../gam/`. The two trees use the archived common Poisson partition for each split. Their PIG and NB leaf parameters use the learned-dispersion model with the default prior. For each leaf and exposure, the script integrates each probability over the fitted parameters before taking the conditional ratio. It verifies every reconstructed leaf against its archived full-count log score.

The last column is the standard deviation of the conditional total for the Poisson GAM under independent test policies with fixed fitted probabilities: the square root of the sum of q(1-q). It conditions on the covariates, exposures, eligible set and fitted GAM. Parameter uncertainty, shared calendar effects and overlap between test splits are outside this calculation.

## Reproduce

From this directory, supply the original French CSV and public pigbcart archive with its `splits` directory. The revision supplement supplies the sibling `../prior_sensitivity/` directory. Requirements are R with mgcv and digest, Python 3 with NumPy and pandas, and a C++17 compiler.

```sh
Rscript gam_calibration.R /path/to/freMTPL2freq.csv /path/to/pigbcart-archive gam_cells.csv
python3 calibration_table.py gam_cells.csv reproduced.csv
```

For a different location of the grouped training/test counts and archived posterior checks, pass `--prior /path/to/prior_sensitivity` to the Python program. `gam_cells.csv` is supplied for replay without a GAM refit. The R script reproduces the original mgcv default starting value. Earlier numerical checks with a different NB starting shape are in the GAM benchmark supplement.
