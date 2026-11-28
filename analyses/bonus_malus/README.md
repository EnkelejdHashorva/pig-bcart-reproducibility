# Within-leaf bonus--malus calculation (revised manuscript, Section 4.2)

`fit_bonus_malus.py` calculates the matched PIG and negative-binomial (NB)
comparison in the paragraph “Allowing for bonus--malus within a leaf.” It reads
the original Poisson-derived common partitions and the default-prior leaf
summary. It fits a shared slope in each family. No private policy data or
previously generated fit is required. The original `freMTPL2freq.csv` is
public; see `baseline/DATA.md` for the precise release and checksum.

Run from the **package root** (the directory containing `baseline/` and
`analyses/`), with Python 3.9 or newer, NumPy and pandas:

```sh
python3 analyses/bonus_malus/fit_bonus_malus.py \
  --archive baseline \
  --data-csv /path/to/freMTPL2freq.csv \
  --common-trees analyses/prior_sensitivity/common_trees.json \
  --posterior-leaves analyses/prior_sensitivity/posterior_leaves.csv \
  --output bonus_malus_results.json
```

The code checks the original order-sensitive policy-ID and test-set
fingerprints, archived row indices and leafwise training/test totals. The raw
CSV must have the same **policy records and row order** as the release described
in `baseline/DATA.md`. The posterior-leaf CSV provides the default-prior
starting values and confirms the common-partition leaf summaries. The
`analyses/prior_sensitivity/` scripts can regenerate it from the public CSV,
archived row indices and `common_trees.json`. These small derived inputs are
part of this code release.

If the original prepared arrays `data_mtpl_r1.npz` through
`data_mtpl_r3.npz` are already available, use `--prepared-dir /path/to/arrays`
instead of `--data-csv`. The original archive includes only split 1's prepared
array. The default directory for `--prepared-dir` is `baseline/results` and
therefore only `--splits 1` can run without supplying another input. The raw
CSV route uses archived split indices, so it does not depend on NumPy's
random-permutation implementation.

In each common tree leaf the count mean is

```
exposure * leaf_frequency * exp(slope * (bonus_malus -
                                  exposure_weighted_leaf_mean_bonus_malus)/10)
```

The slope is common to all leaves within a family. The frequency prior is
Gamma(shape=1, rate=1); independent leaf shape priors are Gamma(2,1),
restricted to `[0.01, 10000]`; the shared slope prior is standard normal.
The `flat` fit fixes the slope at zero, whereas `slope_fit` optimises it with
leaf frequencies and shapes. Predictions use **joint posterior modes**, not
integrated posterior predictive distributions. They are evaluated at recorded
test exposures. The future totals use only test policies with exactly two
claims in one year of capped exposure and assume a further year with unchanged
tariff covariates and the *same* policy frailty.

For the three splits, the run gives 51, 32 and 48 eligible policies. The
PIG/NB slope-fit totals over the hypothetical next year are
`15.0986/14.0163`, `10.3019/9.6160` and `16.0177/14.7517`, matching the
manuscript's rounded values. The within-leaf ten-point relativity is about
`1.17`, `1.13`, `1.15` in either model. Split 1 has 750 observed claims above
the leaf's weighted mean bonus--malus; the flat and slope PIG fits predict
`629.3` and `701.2` respectively (NB `629.0` and `700.6`). These are
one-period checks. The French file has no subsequent policyholder counts to
validate the next-year projections or the frailty-persistence assumption.
