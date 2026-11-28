# Tree uncertainty on the three original PIG1-conj test splits

For each split, fix its training-selected PIG1-conj tree and its training-selected size prior. The comparison averages over every tree that can be obtained by pruning any collection of branches of this tree, including the full tree and the stump. It uses observed training counts only for the posterior weights. The candidate set was found using the training data. This is a local sensitivity calculation conditional on a data-selected set of trees. The unrestricted posterior also includes other cutpoints, variables and topologies. No posterior tree draws were archived, so a direct comparison with unrestricted posterior averaging would require a new search that retains those draws.

## Models and weights

Each leaf has independent priors λ ~ Gamma(1,1) and τ ~ Gamma(2,1) conditional on 0.01 ≤ τ ≤ 10000, with the rate parametrisation. The PIG1 model has mean λv and frailty shape τ. Count probabilities are evaluated from the PIG probability recurrence. Equal exposure and count values are aggregated without approximation. Each leaf's predictive mass function and posterior first two rate moments use the same deterministic integral over the two parameters. The fixed-tree comparison uses the full tree with its parameters integrated by the same calculation.

For a node A at depth d define p = 0.99(1+d)^(-ρ), and let M(A) be the observed-data leaf marginal likelihood. The split-specific values of ρ are 0.587, 1.525 and 1.029. At a terminal node of the maximal tree, the pruning family's total unnormalised weight is (1−p) M(A). At a candidate split on variable j, it is the sum of (1−p) M(A) and p W(left) W(right)/(9 G_j), with G_j the number of distinct original training-grid cutpoints of predictor j. Thus the original tree prior, including all rule probabilities, is conditioned on the finite candidate set. The predictive distribution for each test case weights its ancestor-leaf predictives by the posterior probability of stopping at that ancestor. Tree weights are normalised on the training data once, before any test scores are used.

The uncertainty quantity is the posterior standard deviation of the annual expected rate λ(x) at each held-out covariate vector, then averaged equally over the policies. It excludes future count noise and gives each test record equal weight. The reported fraction of variance due to tree uncertainty is the mean over test covariates of Var_T(E[λ(x)|T,data]), divided by the mean of Var(λ(x)|data) under the conditional family. Paired standard errors equal the standard deviation of the policywise log-score differences divided by the square root of the test size, conditional on trained fits. No inference is pooled across the overlapping splits.

## Reproduction

Needs Python 3 with NumPy and a C++17 compiler. Work from this script directory. The six small files in pruning_inputs are sufficient for the entire computation. In each split, the JSON holds the exact selected tree, the original grid sizes and the checksums. The NPZ holds a histogram over original exact exposure, capped count and terminal leaf, separately for training and test records. It contains no policy identifiers or raw covariate records.

```sh
c++ -O3 -std=c++17 -shared -fPIC pig_quadrature.cpp -o quadrature.so
python3 pruning_check.py 1 2 3
```

To regenerate those sufficient inputs from the project folder, run the same script with `--maria /path/to/Maria --export-counts 1 2 3`. The original data file, data/freMTPL2freq.csv (677,991 rows and 44,267,907 bytes), has SHA-256 626a19a88e0afdad2572597a23d7ecc1e7e6b2b2c008cdba590848aed6f6a1ac. The original split arrays are code/results/data_mtpl_r1.npz to data_mtpl_r3.npz. They were produced by code/prepare_data.py (all policies; split seeds 101–103). The corresponding exact SHA-256 values appear in each JSON and in the replay script. The selected tree text, node summaries, search summaries and pointwise scores used for the extraction checks are in code_v5/results. No pickle is needed.

In extraction mode, the script checks the original SHA-256 for each split and recovers each displayed cutpoint from its full-precision original training grid. It checks all terminal sample sizes, training counts and exposure totals, held-out terminal count bins, the chosen size-prior search score and the archived negative log scores. It obtains the rate integral with adaptive Gauss–Hermite quadrature on log λ conditional on τ, and the outer integral with composite Gauss–Legendre quadrature on the whole bounded log τ interval. It evaluates three quadrature resolutions. At every resolution it also independently enumerates the complete-tree scores and compares the resulting normalizing mass, posterior mean leaf count and full-tree probability against recursive summation. The CSV files give the three resolutions in increasing order.

## Results

| Split | Full tree leaves | Candidate trees | Posterior mean leaves | Log-score gain × 10⁴ (paired SE × 10⁴) | Mean posterior SD of λ, full tree | Mean posterior SD of λ, pruning average | Between-tree share |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30 | 54,061 | 26.92 | +0.224 (0.325) | 0.002666 | 0.003023 | 33.2% |
| 2 | 29 | 34,369 | 26.04 | −0.392 (0.271) | 0.002715 | 0.003316 | 43.6% |
| 3 | 32 | 48,832 | 28.42 | +0.036 (0.284) | 0.002869 | 0.002877 | 8.9% |

The direction of the held-out difference changes across splits. Uncertainty about the annual expected rate can be appreciable even when the change in the mean predictive score is small. The fixed-tree quadrature and original fixed-tree Monte Carlo scores agree to within 0.0000043 nats per test policy across the three splits.
