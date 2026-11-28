# Reproducibility archive — PIG-BCART, v11

The manuscript is supplied separately as a PDF and is not bundled here.
This archive documents the numerical outputs retained in v11 and v12.

Everything needed to reproduce the retained results is in this directory, except
the portfolio CSV, which is public and is identified by source and SHA-256 in
`DATA.md`.

## Four retained outputs

| v11 | What it is | Kind |
|---|---|---|
| Table 1 `tab:fixed-counts` | fixed-law PIG/NB comparison | closed form, no fitting |
| Figure 1 `fig:exposure` | recorded frequency by exposure | data only, no fitting |
| Table 2 `tab:tail` | observed and predicted test counts, each model at its own selected partition | regeneration |
| Table 3 `tab:score-comparisons` | paired held-out score differences at the common Poisson-derived partition | regeneration |

plus the inline portfolio numbers listed in `OUTPUT_MAP.md`.

## Two kinds of reproduction, kept apart throughout

**Regeneration from saved outputs.** Recomputing a reported value from the
stored per-leaf or per-policy results of the original run. No model is fitted, no
chain is run; seconds. Tables 2 and 3 and every inline portfolio number are of
this kind.

**Fresh model fit.** Re-executing the MCMC that produced those stored results.
About 3.5–4 hours per replication; six replications. It is **not** required for
anything here and was **not** performed. `RUN.md` §6 documents it anyway.

Table 1 is neither: a closed-form calculation, recomputed from scratch in under a
second.

`RUN.md` labels every command with its kind.

## Prerequisites

- **Python ≥ 3.11** — required by the pinned dependencies; see `ENVIRONMENT.md`,
  which records how that floor was derived.
- `python3 -m pip install -r code/requirements.txt`
- The portfolio CSV — `DATA.md` gives the source, the SHA-256 and the content
  check.

No R package is needed or provided.

## Shortest route to each output

All commands run **from this directory**. `RUN.md` has them in full.

```sh
export MTPL_CSV=/path/to/freMTPL2freq.csv
export PYTHONPATH="$PWD/code"

python3 splits/verify_data.py                 # 0. check the data first
python3 paper/minimal_counts.py               # 1. Table 1        < 1 s
mkdir -p figures && FIG_DIR="$PWD/figures" FIGURES=exposure \
  python3 code/make_figures_v3.py "$PWD/results"   # 2. Figure 1   seconds
#                                               3. Table 2   RUN.md §3, < 1 s
#                                               4. Table 3   RUN.md §4, < 1 s
python3 code/portfolio_numbers.py             # 5. inline numbers  ~10 s
```

## Layout

```
README.md  DATA.md  RUN.md  OUTPUT_MAP.md  ENVIRONMENT.md  MANIFEST.sha256
code/         the Python reference implementation, its drivers and its tests
code/tests/   the tests the appendix's validation statements refer to
results/      the saved outputs the retained results are computed from
splits/       the exact split-index files, their fingerprints and the checker
paper/        the fixed-law script, its CSV and the reference figure
figures/      empty; FIG_DIR target for regenerated figures
```

`figures/` is deliberately separate from `paper/`: `RUN.md` §2 sets `FIG_DIR`
explicitly so a regenerated plot never overwrites
`paper/fig_exposure_reference.pdf`, which is the figure as it appears in v11.

## Verify the archive

```sh
sha256sum -c MANIFEST.sha256
```

54 files listed in the manifest; 55 files including the manifest itself.

## Corrections made in this packaging pass

1. **`code/requirements.txt`** — removed the `python_requires >= 3.10, < 3.13`
   line. It is setuptools metadata, not requirements-file syntax, and
   `pip install -r` fails on it. The constraint now lives in `ENVIRONMENT.md`.
2. **The Python floor was wrong.** numpy 2.4.4, scipy 1.17.1 and pandas 3.0.2
   each declare `Requires-Python >= 3.11`, so the pinned set needs **3.11**, not
   3.10. The 3.10 floor belongs to environment A, which this file does not pin.
   The `< 3.13` cap was not verified and is no longer asserted.
3. **Commands are now root-relative.** No `cd` into a subdirectory; `PYTHONPATH`
   and `MTPL_CSV` are set once.
4. **`FIG_DIR` is set explicitly** and the supplied figure is kept under a
   distinct name, `paper/fig_exposure_reference.pdf`, so regeneration cannot
   clobber it.
5. **`splits/verify_data.py` added** — a read-only fingerprint comparison. The
   existing `make_fingerprints.py` *writes* the reference file, so running it
   against a different release would erase the discrepancy it was meant to
   reveal.
6. **The analysed CSV is now identified** by source, release and SHA-256.
7. **`results/data_mtpl_r1.npz` is included** at the stated path, and its origin
   in the archived `code/results/` is recorded — the one path in the layout that
   is easy to get wrong.
8. **`code/tests/` and `code/run_reps_v5.sh` are included**, so the appendix's
   validation statements and the fresh-fit route both have their files present.

The duplicate reference LaTeX manuscript has been removed. The `pigbcart/*.py` modules are
unedited; `code/requirements.txt` is the only file under `code/` that differs
from the upstream snapshot.

## Status of this review

Tables 2 and 3 and the inline portfolio numbers were regenerated and checked
against v11; `OUTPUT_MAP.md` records each one, and its final section lists every
verification limitation in one place. **The exposure curve was not freshly
regenerated.** No fit, no chain and no test was run.
