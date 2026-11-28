# PIG-BCART reproducibility materials

This review-stage repository accompanies the revised manuscript on
Poisson--inverse Gaussian leaves for Bayesian CART claims-frequency models.
The manuscript has not yet been accepted for publication. The repository
contains code, exact split indices, small sufficient inputs, aggregate results,
and selected fitted predictions needed to check the reported numerical claims.
It does **not** contain either raw portfolio, policy identifiers, private tree
checkpoints, referee reports, or a PDF of the manuscript.

Permanent repository URL:
<https://github.com/EnkelejdHashorva/pig-bcart-reproducibility>

## Data and versions

The public `freMTPL2freq.csv` is distributed through CASdatasets and mirrored
on OpenML. The analysed CSV has SHA-256
`626a19a88e0afdad2572597a23d7ecc1e7e6b2b2c008cdba590848aed6f6a1ac`.
The published test-row indices depend on the order of its rows. Use
`baseline/splits/verify_data.py` to check both the source and all split
fingerprints before analysing it. The count and exposure caps and preparation
rules are in `baseline/DATA.md`.

`baseline/` contains the archived implementation and summary outputs for the
original study, with instructions and a SHA-256 manifest. Its `README.md` and
`OUTPUT_MAP.md` retain the version labels used when the original calculations
were made. `analyses/` contains the additional calculations used in the current
revision. The two author-specific input paths in the archived runner were
replaced by portable environment-variable settings for this public release.

## Reproduce a result

Run the following from `baseline/`, substituting the absolute path to the
public CSV:

```sh
export MTPL_CSV=/path/to/freMTPL2freq.csv
export PYTHONPATH="$PWD/code"
python3 splits/verify_data.py
python3 paper/minimal_counts.py
```

`baseline/RUN.md` gives the commands for the exposure figure, original
predictive-count table, original paired-score table, and the portfolio
numbers. It distinguishes calculations made from a public dataset, replay
from saved fitted summaries, and fresh MCMC fitting. The accompanying
`baseline/code/requirements.txt` records its Python dependencies.

The folders in `analyses/` have short command-level instructions:

| Revised manuscript result | Directory |
| --- | --- |
| Pearson moment decomposition | `duration/` |
| Alternative fixed-shape estimator, PIG and NB | `factorial_comparison/` |
| Shape-prior sensitivity and conditional renewal frequencies | `prior_sensitivity/` |
| Renewal figure drawn from fitted leaf values | `renewal_figure/` |
| Fixed-leaf timing and mixing diagnostics | `computation/` |
| Averaging over prunings of selected trees | `tree_uncertainty/` |
| Poisson and NB GAM comparison | `gam/` |
| Conditional adjacent-count calibration | `calibration_check/` |
| Within-leaf bonus–malus slope and two-claim projections | `bonus_malus/` |
| Linked-policy experience-rating check using public Spanish data | `spanish_linked_check/` |

See `analyses/README.md` and the README files in the individual directories for
the exact interpretation of the calculations. The smooth covariate extension
is a mathematical remark in the manuscript; no fitted vehicle-age study is
claimed.

## Scope of reproducibility

The baseline archive includes the original split-1 prepared matrix and
selected fitted summaries; it omits the public raw CSV and the Poisson seed
checkpoints. Six fresh tree fits were estimated in the original archive at
roughly 21–24 hours in total, plus seed-tree reconstruction if necessary.
The original archive did not establish bit-for-bit identity of a new complete
fit. Exact short replays of the original scores use its saved summaries.

Some revision comparisons similarly use compact grouped counts, selected
trees, posterior leaf summaries, or held-out pointwise predictions supplied
here. In particular, `analyses/gam/gam_pig1_log_scores.npz` is needed to
replay the reported paired standard errors without a full tree refit. No
longitudinal claim records exist in the French dataset; its next-year
predictions are model implications under a persistent frailty, not observed
validation. The separate Spanish linked-policy calculation uses a public panel
and is documented under `analyses/spanish_linked_check/`; only code and
non-identifying aggregate outputs are included here.

The baseline bundle's SHA-256 manifest is verified from within `baseline/` with
`shasum -a 256 -c MANIFEST.sha256`. Numerical scripts should be run in their
documented working directories and write any new output into a separate
location. From the repository root, `shasum -a 256 -c MANIFEST.sha256` checks
this public review-stage release.
