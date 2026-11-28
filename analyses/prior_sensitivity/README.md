# Sensitivity of inferred dispersion and one-year renewal frequencies

This analysis uses both learned leaf-specific models on each archived, common Poisson-derived partition of freMTPL2freq. The three splits contain 34, 26 and 27 leaves, respectively. The likelihood, exposure convention, count cap at four and Gamma(1,1) frequency prior follow the partition-controlled comparison in the submitted manuscript. The independent shape prior uses the shape–rate convention. We vary (a,b) over (2,1), (2,2), (4,2), (1.5,0.5), (6,2) with support [0.01,10000]. For (2,1) we also use lower bounds 0.0001, 0.001 and 0.1. These are prespecified sensitivity scenarios. All estimates and scores account for the joint posterior uncertainty in leaf frequency and shape.

## Interpretation

For a prospective insured absent from the training data, take one full year as the past exposure and one further full year as the future exposure. Assume a constant cell, a stable annual frequency and the same frailty over the two years. Let p_r be the conditional probability of r claims in the first year given leaf parameters, and let E_D average over their posterior given the training data on this fixed partition. Then

    new annual rate = E_D[lambda]
    renewal annual rate given r = (r+1) E_D[p_(r+1)] / E_D[p_r]
    renewal multiplier = renewal annual rate / new annual rate.

This identity follows from the mixed-Poisson probability recursion. The ratio updates the parameter distribution for the new history. For an insured already included in the training data, their record must appear only once in the conditioning. The reported 10th/90th percentiles for the two-claim rate describe parameter uncertainty in the conditional mean: each parameter value has weight proportional to p_2 times its fitted posterior weight before the new history. These are model-implied expected future counts. The cross-sectional data do not identify persistence or validate renewal calibration.

## Results

The prior span for an individual leaf is its maximum over five prior settings divided by its minimum minus one. Each leaf receives equal weight in the reported medians. The score is mean held-out negative log probability of the recorded count, in natural logarithms, with 67,799 policies per split. The training and test sets overlap across splits.

| Split seed | Leaves | Median PIG shape prior span | Median PIG two-claim multiplier prior span | PIG NLL range, nats/policy | Median default PIG/NB two-claim multiplier ratio |
|---|---:|---:|---:|---:|---:|
| 101 | 34 | 99.9% | 40.1% | 0.0000914 | 1.114 |
| 102 | 26 | 78.7% | 28.3% | 0.0000234 | 1.140 |
| 103 | 27 | 73.9% | 27.3% | 0.0000588 | 1.122 |

At fixed Gamma(2,1), lowering the bound from 0.01 to 0.0001 changed the PIG two-claim multiplier by less than 0.004% in every fitted leaf. Raising it to 0.1 produced maximum absolute relative changes of 3.77%, 6.49% and 1.43% in the three splits. The five prior choices affected shape and renewal relativities substantially in some leaves. For instance, the most prior-sensitive leaf for the split with seed 101 was leaf 11, which contained 4,811 training policies, 80 claims and 3,270.83 policy-years. Its default posterior median shape was 0.952 (10th and 90th percentiles 0.284 and 2.818), its new-policy rate 0.0249, and its conditional future rate after two claims 0.1588. The model-implied two-claim multiplier ranged from 2.21 to 8.38 over the five priors. This leaf was selected to illustrate the largest observed relative change.

## Reproduction

Use Python 3, NumPy, pandas 2.2+ and a C++17 compiler available as `c++`. SciPy is required only for the independent reference checks. Run these commands in this folder.

```
python3 sensitivity.py --fine --out posterior_leaves.csv
python3 summarise.py
python3 sensitivity.py --out coarse.csv
python3 validate.py coarse.csv posterior_leaves.csv
```

The included `counts_by_leaf.csv.gz` contains grouped frequencies for the calculation, with one row per split, sample, leaf and exposure. Columns n0 through n4 count policies with each recorded count. It contains 610,192 training and 67,799 test policies per split. The grouped table can be reconstructed from the public raw CSV and the three test-row files in the manuscript's reproducibility archive.

```
python3 prepare_counts.py /path/to/freMTPL2freq.csv /path/to/archive/splits rebuilt.csv.gz
python3 sensitivity.py --grouped rebuilt.csv.gz --fine --out rebuilt_posterior.csv
```

`common_trees.json` specifies the three exact partitions, covariate order, thresholds, child indices and source fingerprints. The left branch uses strict inequality. Vehicle brand and region are ranked by training-set claims per exposure within each split. The sorted 1-based test rows refer to the source after retaining positive exposures. We verified equality of the entire decompressed grouped file reconstructed from the public inputs with the file constructed independently from the three original checkpoint trees and training/test matrices. All six original input byte hashes were checked against the original run provenance.

The C++ routine evaluates the marginal likelihood for each leaf, using the positive PIG recursion or NB recursion. Numerical integration uses product quadrature in log frequency and log shape. The log-frequency range is [-14,4] with Gauss–Legendre panels concentrated near the empirical frequency. Log shape ranges over the entire prior support, using composite trapezoids. The refined run doubles the number of log-shape intervals per decade to 40 and uses 12 nodes per log-frequency panel. All 1,392 fitted leaf/prior/model combinations were checked under both grids. The largest relative change in two-claim multiplier was 0.031%, the largest relative change in posterior median shape 0.175%, and the largest absolute change in average test NLL 0.0000000032 nats/policy. Individual 10th/90th percentiles can change by up to 2.3% across grids. Independent Bessel-function and negative-binomial checks agreed with the grouped likelihood to within 7e-9 log units over the validation cases.

`posterior_leaves.csv` contains the leaf estimates, history-conditional frequencies, multipliers, parameter intervals and total negative log score in that leaf's test group. `scores_by_prior.csv` and `split_summary.csv` collect the aggregate results. The same-split default-prior log-score advantage of PIG over NB is 0.205, 0.224 and 0.101 in units of 1e-4 nats/policy by quadrature. The submitted table reports 0.187, 0.224 and 0.110 using MCMC-based posterior averages.
