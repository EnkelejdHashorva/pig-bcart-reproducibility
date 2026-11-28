# Spanish linked-policy experience-rating check

This directory contains the code and non-identifying aggregate outputs for the
linked-policy calculation reported in the response to the referee. It is a
review-stage supplementary calculation, not evidence that the manuscript has
been accepted.

## Public source

The source is the Spanish motor-insurance panel of Espinosa, Lledo and Atance,
Mendeley Data, version 1: <https://doi.org/10.17632/sw4jmdb2sm.1>. The related
Data in Brief article is <https://doi.org/10.1016/j.dib.2026.112883>.

The raw archive, `mmc2.csv`, the reduced policy-level panel, insured identifiers,
and policywise fitted scores are deliberately not redistributed here. The saved
CSV files contain only aggregate counts, fitted summaries, and paired-score
summaries.

## Files and reproduction

The commands below assume Python 3 with NumPy and pandas and are run from this
directory. Let `SOURCE.zip` denote the downloaded Mendeley archive.

```sh
python3 data/extract.py SOURCE.zip panel.csv
python3 data/audit.py panel.csv data
python3 data/components.py SOURCE.zip data
python3 model/pilot.py SOURCE.zip model/material \
  --history-year 2023 --endpoint liability_property_claims --refine
python3 model/pilot.py panel.csv model/fine \
  --history-year 2023 --endpoint liability_claims --refine
```

`data/extract.py` writes only the fields used in the linked analysis.
`data/audit.py` checks the annual panel and follow-up cohorts.
`data/components.py` checks how the source's total liability count relates to
its property-damage and bodily-injury components.

`model/material/` uses property-damage liability claims, which form a coherent
count definition for the main check. Among the 353 full-year policies with two
such claims in 2023 and full-year cover in 2024, the observed 2024 total is 102;
the aggregate expected totals are 106.23 under PIG, 98.22 under NB, and 43.72
without using the 2023 policy history. The paired PIG-minus-NB log-score gain is
-0.00040 per policy (standard error 0.00215), whereas the gain from using policy
history is about 0.073 nats per policy under either frailty law.

`model/fine/` uses the source's total liability count. This combines claim
components that are sometimes recorded separately; its two-claim row is
therefore a count-definition diagnostic rather than a clean comparison of
frailty laws. The supplied aggregate output is retained for transparency.

The fitting script uses 2023 for parameter estimation, cross-fits over five
deterministic folds of policy identifiers, and scores linked 2024 outcomes.
No 2024 outcome enters parameter estimation. The policywise intermediate
`individual.csv.gz` is ignored by Git and must not be published.
