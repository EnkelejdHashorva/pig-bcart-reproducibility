# Empirical supplement for the revised manuscript

The analyses use the recorded, capped counts of the original freMTPL2freq study and its original training/test splits. A positive difference in mean log score favours the first model in a contrast. Observe the sign and unit specified in each individual output file. Uncertainty for paired held-out comparisons conditions on the fitted models. The splits overlap.

| Folder | Manuscript result | Reproduction |
|---|---|---|
| duration | Equation (6), an exact decomposition of the Pearson denominator | Run duration_decomposition.py with the raw CSV as its positional argument. The supplied CSV gives the calculated components. |
| factorial_comparison | Table 4, two ways to fix dispersion in both PIG and NB | Replay the new comparisons from the grouped inputs, using the instructions in its README. |
| prior_sensitivity | Section 4.2, shapes and prospective two-claim renewal factors | Grouped data, exact common partitions, estimated values, script, and independent checks are included. |
| renewal_figure | Figure 2 | From the analyses directory run `Rscript renewal_figure/make_figure.R prior_sensitivity/posterior_leaves.csv fig-renewal.pdf`. |
| computation | Section 4.3, search timings and effective sample sizes | Includes raw pilot traces and exact split-1 common tree. To repeat the pilot use the sampler and prepared split in the original reproducibility archive referenced in the paper. |
| tree_uncertainty | Section 4.3, averaging over every pruning of each selected PIG tree | Includes compact input data and exact split rules for a standalone replay. |
| gam | Section 4.4 and Table 5 | Includes policywise scores in the order of the publicly released test indices. The paired comparison uses the original archive. Refitting the GAMs also requires the original public CSV. |
| calibration_check | Section 4.4 and Table 6 | Reproduces the split-specific numbers of policies with exactly two or three claims within adjacent count categories, using the GAMs and learned-shape leaves on the common partition. |
| spanish_linked_check | Linked-policy experience-rating check reported in the response to the referee | Provides the public-data extraction and scoring code, along with the non-identifying aggregate outputs used in the response. |

The supplements contain a mix of aggregate inputs and model outputs. The raw
French and Spanish portfolios are not redistributed. Their public sources are
identified in the relevant documentation. The additional code does not require
access to the authors' private tree checkpoints to reproduce the reported new
comparisons.
