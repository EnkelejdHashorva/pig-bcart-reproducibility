# Environment

## Python

**Python ≥ 3.11 is required by the pinned dependencies.**

This was checked rather than assumed. The `Requires-Python` metadata of the
exact pinned versions:

| package | pin | `Requires-Python` |
|---|---|---|
| numpy | 2.4.4 | **>= 3.11** |
| scipy | 1.17.1 | **>= 3.11** |
| pandas | 3.0.2 | **>= 3.11** |
| matplotlib | 3.10.9 | >= 3.10 |
| pytest | 9.1.1 | >= 3.10 |
| mpmath | 1.4.1 | >= 3.9 |

The binding constraint is 3.11, set by numpy, scipy and pandas together.

**Exercised on Python 3.11.15 only.** 3.12 and 3.13 are untested here — not
excluded, simply not tried. Treat 3.11 as the supported version and anything
later as unverified.

### Correction made in this packaging pass

The upstream `requirements.txt` carried

```
python_requires >= 3.10, < 3.13
```

Two problems, both fixed:

1. **It is not requirements-file syntax.** `python_requires` is setuptools
   metadata; `pip install -r requirements.txt` fails on that line. The
   constraint has been moved out of the file and into this document.
2. **The floor was wrong for the pinned set.** `>= 3.10` is consistent with
   *environment A* (numpy 2.2.6, scipy 1.15.3), but the file pins *environment
   B*, which needs 3.11. The upper bound `< 3.13` was not verified and is not
   asserted here; none of the pins declares an upper bound of its own.

The `pigbcart/*.py` modules are unchanged. `code/requirements.txt` is the only
file in `code/` that differs from the upstream snapshot, and the change is
confined to comments and the removal of that one line.

## Installing

```sh
python3 -m pip install -r code/requirements.txt
```

`matplotlib` is needed only for Figure 1; `pytest` and `mpmath` only for
`code/tests/`, which no command in `RUN.md` invokes. Table 1 needs **no
third-party package at all** — `paper/minimal_counts.py` uses the standard
library only.

## Two environments have produced results for this project

They are not the same, and the distinction is recorded in `requirements.txt`
itself.

| | Python | numpy | scipy | pandas |
|---|---|---|---|---|
| **A** — the machine the archived portfolio runs were made on | 3.10.12 | 2.2.6 | 1.15.3 | 2.3.3 |
| **B** — the container the v5 corrections and checks were run in | 3.11.15 | 2.4.4 | 1.17.1 | 3.0.2 |

`pip install -r code/requirements.txt` reproduces **B**. The saved outputs in
`results/` were produced under **A**.

This matters less than it looks for what `RUN.md` does, because every command
there is a regeneration, a data-only calculation or a closed-form calculation —
none redraws a random number. It matters for a fresh model fit, and the
project's own rule applies there: when two code versions are compared, run both
on one machine, so a code change is never confounded with a library change.

## Version sensitivity that was checked

NumPy's `Generator` stream is **not** guaranteed stable across versions, so it
was checked: at the same seed, numpy 2.2.6 and 2.4.4 produce identical simulated
counts, exposures to ten decimal places, covariates to twelve, and identical raw
`standard_normal`, `gamma`, `poisson` and `random` draws for every call this code
makes. Within 2.2–2.4 the two environments are interchangeable for these
purposes.

`numpy.trapezoid` requires numpy ≥ 2.0 (it is `trapz` before that).

## What each library is used for

- **numpy** — `Generator.<dist>`, `bincount`, `trapezoid`
- **scipy** — `special.gammaln`, `digamma`, `exp1`, `kv`,
  `gammainc`/`gammaincc`, `stats.gamma`/`norm`; `integrate.quad`/`dblquad` in
  tests and references only
- **pandas** — reading and writing the saved CSVs
- **matplotlib** — Figure 1
- **mpmath** — high-precision references in `code/tests/` only

## Threads

The drivers pin every BLAS pool to one thread before importing numpy:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Without this, a run with `WORKERS` processes opens `WORKERS × cores` threads on
`cores` cores and spends its time context-switching. Nothing in `RUN.md` needs
it — those commands are single-process and short — but a fresh fit does, and
`run_reps_v5.sh` sets it.

## Hardware and runtime

Every command in `RUN.md` runs on one core in under about ten seconds. The
largest input is the 44 MB portfolio CSV, which is not shipped here.

A fresh model fit is a different matter — see `RUN.md` §6.
