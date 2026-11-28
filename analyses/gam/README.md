# Additive-model benchmark for the IME revision

The benchmark uses the original six held-out policy sets. Both the GAM and the tree report the negative mean of the log probability assigned to the observed capped count on the test records, in nats per policy. The tree predictions average over leaf-parameter draws on each model's own selected tree. The GAM predictions use the fitted parameters. Differences between these complete procedures incorporate both their mean models and their treatment of dispersion and estimation uncertainty.

## Model specification

A log exposure offset and nine covariates are common to both GAMs. Area, vehicle power, brand, fuel type and region have categorical main effects. Capped vehicle age, driver age, bonus–malus and log population density have penalized cubic regression splines with basis dimensions 8, 10, 8 and 8. There are no interactions. Each split uses its own training data for coefficient and smoothing parameter estimation, with fast REML in mgcv::bam. The negative binomial (NB) GAM additionally estimates a common positive shape with conditional variance equal to the fitted mean plus the squared fitted mean divided by shape. The Poisson GAM uses the same formula. No held-out scores enter model tuning. Counts, exposure, ages and bonus–malus follow the caps used for the trees. No claim-derived rank is needed for a nominal factor in an additive regression. Exposure enters the regression only as an offset.

## Complete-portfolio comparison

| Model or contrast | Split 1 | Split 2 | Split 3 |
|---|---:|---:|---:|
| Poisson GAM, negative mean log score | 0.156488 | 0.156620 | 0.160023 |
| NB GAM, negative mean log score | 0.156022 | 0.156420 | 0.159738 |
| PIG1-conj, negative mean log score | 0.156071 | 0.155831 | 0.159303 |
| NB1-leaf, negative mean log score | 0.156366 | 0.155950 | 0.159565 |
| Mean log score, PIG1-conj minus NB GAM, ×10⁴ (paired SE) | −0.49 (2.55) | 5.89 (2.58) | 4.34 (2.69) |

Lower values are better in the first four rows. The gain in the last row favors PIG when positive. The standard error is the sample standard deviation of policy-level score differences divided by the square root of the number of test policies, conditional on fitted models and treating policies within the test split as independent. The overlapping splits cannot be pooled as independent replications. The predictive ranking varies across splits. The NB GAM predicts 12.6, 13.2 and 13.1 policies with at least three claims against 12, 7 and 9 respectively. The Poisson GAM predicts 4.0, 4.0 and 4.1.

The default NB shape iteration issued a step warning on full-portfolio splits 1 and 2. Repeating the three full-portfolio fits from shape 1.35 converged without warnings and changed each score by less than 1.1 × 10⁻⁹ nats per policy. A separate initial shape of 3 gave the same scores to six decimal places. Set GAM_NB_INITIAL to a positive value to reproduce the alternative initialization.

For the full-year subset, Poisson GAM negative mean log scores are 0.204757, 0.198939 and 0.196894. The corresponding PIG1-conj scores are 0.205786, 0.199959 and 0.198973. The Poisson GAM's log-score gains are 10.29 (7.19), 10.19 (6.47) and 20.79 (7.66) in the same ×10⁴ units. Estimated NB shape exceeds two million in every full-year fit and is numerically close to the Poisson limit. We use the Poisson GAM for this subset comparison. The restricted cohort has its own covariate composition and risk mix.

## Reproduction

Unpack the manuscript's pigbcart reproducibility archive and supply the original freMTPL2freq.csv. Run from the folder containing the benchmark scripts. R requires mgcv and digest. For the optional paired comparisons Python requires NumPy. The R code checks both the full prepared and held-out policy-ID SHA-256 fingerprints on all six splits, their sizes, their observed claims and exposure totals before fitting. The original raw CSV has SHA-256 626a19a88e0afdad2572597a23d7ecc1e7e6b2b2c008cdba590848aed6f6a1ac.

    Rscript benchmark_gam.R freMTPL2freq.csv pigbcart-archive output

The script writes gam_scores.csv (including numerical warnings and observed/predicted test counts), gam_tree_comparisons.csv (comparisons with both own and common partitions) and gam_session.txt. The score reference files and all six held-out index files supplied with the archived submission were matched byte-for-byte to the reference files used here.

To reproduce the reported paired standard errors and scores directly, put the supplied benchmark files together and run the following command. It needs the published split files and aggregate scores from the original archive, plus NumPy. No raw data, private model output or refit is needed for this replay.

    python3 paired_gam_tree.py pigbcart-archive output/gam_tree_paired.csv

The compressed file gam_pig1_log_scores.npz contains only the selected-tree PIG1-conj and two GAM log-score vectors per split and a SHA-256 fingerprint of the one-based public test-row sequence. Each vector follows the order in the original archive’s split_TAG_test_rows.csv.gz. No additional policy identifiers, covariates, exposures or claim counts are distributed. Before computing each standard error, the script checks the ordered split fingerprint and verifies the mean tree score against the original published summary. The output's gain is GAM minus PIG1-conj. Negate it for the full-portfolio PIG1-conj minus NB GAM contrast in the manuscript passage.

To refit the two GAMs and substitute their fresh policy-level scores when paired with the supplied tree scores, run:

    GAM_POINTWISE_DIR=pointwise Rscript benchmark_gam.R freMTPL2freq.csv pigbcart-archive output
    python3 paired_gam_tree.py pigbcart-archive output/gam_tree_paired.csv --pointwise-dir pointwise --gam-scores output/gam_scores.csv

Before packaging, the original per-policy tree scores were mapped from their fitting order to the published sorted test-row order. All six mappings reproduced the exact test-row indices, counts and exposures. The packaged replay and the fresh-GAM replay were checked against the paired results from the original model-run files.
