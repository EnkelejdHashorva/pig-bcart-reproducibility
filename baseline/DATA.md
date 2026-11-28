# Data: source, version, preparation, splits and the row-order check

## The exact file analysed

**Not shipped in this archive** — it is public and redistributed by its
maintainers, and at 44 MB it is better fetched than copied. It is identified
here precisely, because releases differ and the split indices are positional.

| | |
|---|---|
| file name | `freMTPL2freq.csv` |
| **sha256** | `626a19a88e0afdad2572597a23d7ecc1e7e6b2b2c008cdba590848aed6f6a1ac` |
| size | 44,267,907 bytes |
| source | `freMTPL2freq` from the **CASdatasets** R package (Dutang and Charpentier); also mirrored on OpenML |
| release identified by | 677,991 policies after preparation (earlier releases give 678,013) |
| provenance | a CSV export of the `freMTPL2freq` table, written by R's `write.csv` |

```sh
sha256sum freMTPL2freq.csv
# 626a19a88e0afdad2572597a23d7ecc1e7e6b2b2c008cdba590848aed6f6a1ac
```

A different digest does **not** mean the data are wrong — any re-export of the
same table differs byte for byte (line endings, quoting, column order). It means
the byte-level identification fails and you must fall back on the content check
below, which is the one that actually matters.

Obtain it with:

```r
install.packages("CASdatasets", repos = "http://cas.uqam.ca/pub/", type = "source")
data("freMTPL2freq", package = "CASdatasets")
write.csv(freMTPL2freq, "freMTPL2freq.csv", row.names = FALSE)
```

### One trap in the public export

The export in circulation writes a single identifier in scientific notation —
`IDpol` as `1e+05`. Software that types the column as text and software that
types it as a number then disagree about which policy that row is. One row of
677,991, invisible to a row count and to an unordered comparison. The numeric
reading is canonical; `prepare_data.py` reads the column as a number, and
`splits/verify_data.py` renders it the same way.

## Preparation

`code/prepare_data.py`, function `load()`. In order:

1. `ClaimNb` capped at 4 — affects **8** policies.
2. `Exposure` capped at 1 year — affects **1,224** policies.
3. Policies with non-positive or missing exposure dropped — **0** in this
   release.
4. `MTPL_SUBSET=fullyear` only: keep `Exposure >= 0.999`, **before** splitting —
   169,340 of 677,991.
5. `VehAge` capped at 20, `DrivAge` at 90, `BonusMalus` at 150.
6. `Area` mapped A–F to 1–6; `VehGas` to an indicator for diesel; `Density` on
   the log scale.
7. In `encode_and_split()`: `VehBrand` and `Region` replaced by the rank of
   their empirical claim frequency **in the learning set only**, so the test set
   never enters the encoding; a level seen only in the test set takes the middle
   rank.

Steps 1–4 fix the row set and the row order. Steps 5–7 change neither.

Result: **677,991** policies, **26,405** claims, mean exposure **0.5285**,
annual frequency **0.0737**, **3.68%** of policies recording a claim. These are
the values v11 §4 quotes and they recompute exactly from the file.

## Exposure treatment

Exposure is the offset, not a covariate: a policy's conditional Poisson rate is
\(\lambda_A v_j Z_j\). Two frailty conventions are fitted:

- **PIG1** — \(Z_j \sim \mathrm{IG}(1, \tau_A)\): frailty variance \(1/\tau_A\)
  regardless of exposure.
- **PIG2** — \(Z_j \sim \mathrm{IG}(1, \tau_A v_j)\): count variance
  \(\lambda v_j + \lambda^2 v_j/\tau\).

The cap at one year is what makes "full-year" well defined. The **full-year
subset** is 25.0% of policies and 47.3% of total exposure. On it exposure is
essentially constant, so the covariance term of the moment-estimator
decomposition vanishes by construction. v11 states that the subset is selected by
recorded exposure and therefore identifies no mechanism.

Recorded frequency falls with recorded exposure: 1.0272 per policy-year for the
13,603 records under four days, 0.3023 for the 17,651 records of four to eleven
days, 0.0547 for the 169,340 full-year records. That is the content of Figure 1.

## Splits

Three seeded 90/10 splits of the prepared frame, seeds 101, 102, 103, giving
**610,192** learning and **67,799** test policies each; three of the full-year
subset with the same seeds, giving 152,406 and 16,934. Test sets overlap pairwise
by 9.9–10.1% ("about a tenth").

The original partitions came from NumPy's PCG64 permutation, which is not
portable across languages and not guaranteed across NumPy versions. **The
partitions themselves are published as row-index files** and should be used in
preference to re-deriving them from the seed:

```
splits/split_manifest.csv          tag, seed, n_rows, n_train, n_test, file
splits/split_r1_test_rows.csv.gz   1-based test row indices, split 1
splits/split_r2_test_rows.csv.gz
splits/split_r3_test_rows.csv.gz
splits/split_fy1_test_rows.csv.gz  full-year subset, split 1
splits/split_fy2_test_rows.csv.gz
splits/split_fy3_test_rows.csv.gz
splits/split_fingerprints.csv      the reference fingerprints (read-only)
splits/verify_data.py              compares your copy against them
splits/seq_checksum.py             the order-sensitive checksum
splits/export_split_indices.py     regenerates the six index files
splits/make_fingerprints.py        REGENERATES split_fingerprints.csv — see below
```

Only the test indices are stored; the learning set is the complement.

## The row-order check

The indices are **positional**. A frame holding the same policies in a different
order has the same row count, passes a count check, and then selects a different
set of policies with no error. On split 1 such a frame would share only about
10% of its test policies with the intended one.

`split_fingerprints.csv` therefore records, per tag, quantities a reordering must
move: an order-sensitive checksum of the whole prepared `IDpol` sequence; the
same checksum at the test indices; the first and last selected identifier; and
the claim and exposure totals over the test rows. SHA-256 of the two identifier
sequences is recorded alongside.

### Run the comparison

```sh
MTPL_CSV=/path/to/freMTPL2freq.csv python3 splits/verify_data.py
```

From the archive root. It uses `prepare_data.load()`, so it checks the same
frame the analysis builds rather than a reimplementation. Exit status 0 if every
check passes.

**It is read-only and preserves the supplied reference fingerprints.** This is
the distinction that matters: `make_fingerprints.py` *writes*
`split_fingerprints.csv`, so running it against a different release would
silently replace the reference values with that release's values and the
discrepancy would vanish. Use `make_fingerprints.py` only when deliberately
minting fingerprints for a new release.

Reference values, for reading by eye:

| tag | prepared rows | test rows | first…last test `IDpol` | test claims | test exposure |
|---|---:|---:|---|---:|---:|
| r1 | 677,991 | 67,799 | 21…6114326 | 2,630 | 35957.274869 |
| r2 | 677,991 | 67,799 | 13…6114330 | 2,626 | 35818.142609 |
| r3 | 677,991 | 67,799 | 1…6114328 | 2,709 | 35819.746415 |
| fy1 | 169,340 | 16,934 | 16692…5069180 | 944 | 16934.000000 |
| fy2 | 169,340 | 16,934 | 16642…5066075 | 919 | 16934.000000 |
| fy3 | 169,340 | 16,934 | 16644…5067155 | 906 | 16934.000000 |

The checksum is a polynomial rolling hash modulo \(2^{31}-1\), defined in
`seq_checksum.py`. It is not cryptographic and is not claimed to be: it detects a
reordered, re-filtered or different release, not a crafted collision.

## Prepared split arrays

`results/data_mtpl_r1.npz` holds the prepared learning and test matrices for
split 1 — `Xtr, Ntr, vtr, Xte, Nte, vte` and the feature names. Figure 1 reads
it. It contains prepared data only, no model output.

It comes from the **archived** `code/results/`, not from `code_v5/results/`;
that is where the original run left it, and it is the one path in the layout
that is easy to get wrong. The equivalent files for the other five splits are
not shipped; `prepare_data.py` regenerates any of them (`MTPL_SEED = 100 + r`,
`MTPL_SUBSET = all | fullyear`).
