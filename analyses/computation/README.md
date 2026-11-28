# Computational comparison on freMTPL2freq

The archived full-portfolio runs and the new fixed-leaf pilot answer different parts of the computational question. Both use model PIG1-conj with policy-level inverse Gaussian frailty and model NB1-leaf with learned leaf-specific gamma shape.

## Archived full-portfolio timings

`archived_runtime.csv` reports two elapsed phases for each model and split. The search field spans six tree-size priors, two restarts each and 800 sweeps per restart. The second field covers two 800-sweep fixed-tree chains, one on the selected tree and one on the common tree, including scoring and predictive checks. Both clocks exclude initial shared Poisson seeding, and the subsequent marginal-DIC checks for six candidates. Three model workers were scheduled concurrently in the full-portfolio archive. These are historical wall times, sensitive to contention and job ordering. The stored historical results contain acceptance rates, which do not establish tree-chain effective sample size.

## New controlled pilot

The training counts, durations and covariates are the 610,192 records in the paper's released split-1 NPZ. The tree is an exact JSON export of the unrounded split-1 Poisson seed selected for common-partition comparisons. Of its 34 leaves, the two chosen by size are the smallest and the lower median (ranks 1 and 17). Node 66 has 1,038 policies, 365.95 policy-years and 55 claims. Node 23 has 11,261 policies, 4,375.54 policy-years and 468 claims. No test outcomes enter.

With independent priors across leaves the conditional-on-tree posterior factorises, permitting the leaf updates to run separately. Both models use the original Python parameter/frailty kernels, independent Gamma(1,1) frequency and Gamma(2,1) shape priors (shape truncated to [0.01,10000]), and the default three marginal shape moves per sweep. Four chains use dispersed shape starts 0.1, 0.5, 2, 8. Each discards 200 warm-up sweeps and keeps 800 unthinned draws. All 16 chains ran serially on one Mac, with model order alternated by chain and major BLAS thread pools restricted to one thread. Other tasks may have been running on the host. Wall and process CPU times are recorded separately. Elapsed time includes warm-up, sampling and logging; it excludes data import and post-run summaries.

For each scalar quantity, `sampler_summary.csv` reports the posterior mean and standard deviation, a mean ESS estimate using Geyer's initial positive and monotone paired-autocorrelation sequence on split chains (conservatively capped at the number of draws), its Monte Carlo standard error, and the maximum of split rank-normalised and folded R-hat. The ESS rate divides the retained ESS by the sum of elapsed wall time across all four chains. `chain_timings.csv` retains seeds, individual timings and shape proposal acceptance. `retained_draws.npz` has arrays [four chains, 800 draws, three quantities] in the order frequency, log shape, conditional two-claim renewal rate.

For the last diagnostic, compute the next-year rate conditional on each parameter draw and two prior claims in one full year under a persistent frailty. For NB this is λ(s+2)/(s+λ). For PIG it is λ√{s/(s+2λ)} (q²+3q+3)/(q²+q), q=√{s(s+2λ)}. Its Monte Carlo behaviour is reported because it is a pricing functional of interest. Averaging this diagnostic under the training posterior alone is distinct from the predictive calculation which also reweights parameter draws by the probability of the incoming two-claim record.

The pilot measures fixed-leaf updating. Whole-tree move mixing, posterior averaging over structures, marginal-evidence evaluation in tree proposals and sampling regimes outside these two leaves require their own checks. Timings are implementation- and hardware-specific. Different local libraries may alter both timings and draws.

## Reproduce

Extract the authors' released reproducibility archive, then run the following commands with the path to its top-level directory in ARCHIVE. These commands write new output into a separate folder.

```sh
mkdir -p results
python3 compare_leaf_samplers.py --code "$ARCHIVE/code" --npz "$ARCHIVE/results/data_mtpl_r1.npz" --out results
python3 archived_runtime.py "$ARCHIVE/results" results/archived_runtime.csv
```

`environment.txt` records the pilot environment and checksums of the original sampler modules. The portable JSON tree was exported from the second element of the archived authors' split-1 seed checkpoint, SHA-256 ca58b8d20eca8dca460e9b7def3a975cfaec084526c6b4a335f4621589b6c2c1. The script checks the released split-1 NPZ checksum independently.

A replay with the portable JSON tree, code taken directly from the released archive and the released NPZ reproduced all four retained trace arrays element for element. The wall-clock summaries refer to the first run.
