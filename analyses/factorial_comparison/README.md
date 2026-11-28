# Alternative frozen shape on the archived common partitions

The comparison uses the exact Poisson-derived common partition for each of the three original 90/10 splits of the entire portfolio and, separately, of the full-year subset. The full-portfolio common trees have 34, 26 and 27 leaves. Each shape is estimated from training policies in its own leaf. The Pearson estimator is the corrected, exposure-weighted estimator in the paper. Its alternative estimates the same shape under constant within-leaf frequency using the second factorial moment. Writing λ̂ = ΣN/Σv, it sets

κ̂_F = λ̂² Σv² / [ΣN(N−1) − λ̂² Σv²].

Both estimators use the original frozen-shape convention. Nonpositive denominators, no training claims or fewer than two policies give κ=10,000. Other values are clipped to [0.01, 10,000]. Each model uses the same Gamma(1,1) frequency prior (shape, rate) as the archived fits. For each fixed shape we integrate the original observed-count likelihood over the frequency, then average the held-out count mass under this posterior. This isolates the choice of estimator and removes Monte Carlo error from the two frozen fits. The archive's learned-shape scores retain their original Monte Carlo error. All calculations use the study's capped input counts. The score is the log predictive mass at the recorded count, including at four, to match the original Table 3.

## Reproduction

Requires Python, NumPy and SciPy. From this directory execute the following commands.

```sh
python3 factorial_comparison.py --family NB --groups factorial_groups.csv.gz --out replay
python3 factorial_comparison.py --family PIG --groups pig_factorial_groups.csv.gz --out replay
```

The grouped files contain the training and test multiplicities at each (split, leaf, exposure, count) combination. For observed test groups they also contain the archived frozen-Pearson and learned-shape common-partition log predictive masses. Zeroes in these columns for groups with zero test multiplicity are ignored. The alternate command below regenerates the grouped files from the authors' project (run once for each family).

```sh
python3 factorial_comparison.py --family NB --project /path/to/Maria --out regenerated
python3 factorial_comparison.py --family PIG --project /path/to/Maria --out regenerated
```

The export checks the prepared arrays and common tree against the hashes in each V5 checkpoint and verifies equality of archived scores within every group. Files named *_leaves.csv report each shape, boundary fallback, posterior mean frequency and quadrature precision check. Files named *_scores.csv report the gain of the first fit over the second, multiplied by 10,000 nats per test policy. The paired standard error uses the standard deviation of the policy-level differences divided by the square root of the number of test policies, conditional on the training data and partition. It excludes training and simulation uncertainty. Each split is reported separately. Archived learned-minus-Pearson differences reproduce Table 3. The archived Pearson estimates and deterministic Pearson estimates differ slightly because the former used a finite MCMC run.

## Mathematical interpretation

For a mixed-Poisson leaf with constant annual frequency λ and unit-mean frailty of variance 1/κ, E[N(N−1) | v] = λ²v²(1+1/κ). Under bounded positive exposures, a finite fourth frailty moment and λ tending to zero, Var[(N)_2|v] = 2(1+1/κ)λ²v² + O(λ³). Thus exposure variation cannot give the order-λ single-claim term appearing in the Pearson variance. Estimating λ and counting the limited number of multiple claims still introduce uncertainty.

With heterogeneous frequencies, the untruncated reciprocal-shape estimator targets (1+1/κ)E[λ²v²] / (λ̄² E[v²]) − 1, where λ̄=E[λv]/E[v], under an i.i.d. sampling law with the required finite moments. This target can differ from 1/κ. Scaling each λ by ε leaves the ratio unchanged. Across all 677,991 records, Σ(N)_2 = 3,124 and Σv² = 279,268.214, giving a factorial shape of 0.9432 (original Pearson shape 0.0535). Among the 169,340 one-year-after-capping records the factorial and Pearson shapes are both approximately 1.455. These estimates diagnose sensitivity to a specific estimator and do not identify residual frailty independently of variation in mean frequency.
