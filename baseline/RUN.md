# Commands

**Every command below is run from the archive root** — the directory holding
this file. Nothing needs a `cd` into a subdirectory.

Each block says whether it is a **fresh calculation**, a **data-only
calculation**, or a **regeneration from saved outputs**. Sections 1–5 fit no
model, run no MCMC, and each finishes in seconds. Section 6 is the optional
fresh fit and is **not** run by anything here.

Set these once:

```sh
export MTPL_CSV=/path/to/freMTPL2freq.csv     # see DATA.md for source and SHA256
export PYTHONPATH="$PWD/code"
```

---

## 0. Check your copy of the data first

**Data-only.** Read-only: it compares against `splits/split_fingerprints.csv`
and never rewrites it.

```sh
python3 splits/verify_data.py
```

Checks all six split tags. Do this before anything that uses the split indices —
they are positional, and `DATA.md` explains what goes wrong silently if the
release or the row order differs.

## 1. Table 1 — fixed-law illustration (`tab:fixed-counts`)

**Fresh calculation, from scratch.** Python standard library only: no numpy, no
fitting, no simulation, no random numbers.

```sh
python3 paper/minimal_counts.py
```

Writes `paper/minimal_counts.csv` beside the script and prints nine rows: for
each \((\tau,\mu)\) in \(\{0.5,1,2\}\times\{0.01,0.05,0.1\}\), the
total-variation distance, the squared Hellinger distance, the ratio
\(e_2/e_2'\) of credibility factors after two claims, and the Chernoff tail
bound. It sums over \(r=0,\dots,1000\) and asserts each mass function sums to 1
within \(2\times10^{-14}\).

The shipped `paper/minimal_counts.csv` is the reference output; the script
overwrites it in place, so copy it aside first if you want to diff.

## 2. Figure 1 — recorded frequency by exposure (`fig:exposure`)

**Data-only calculation.** Reads prepared split arrays and plots; no model
output is involved.

```sh
mkdir -p figures
FIG_DIR="$PWD/figures" FIGURES=exposure python3 code/make_figures_v3.py "$PWD/results"
```

`FIG_DIR` is set explicitly so the regenerated figure lands in `figures/` and
**the supplied reference PDF is never overwritten**:

| | |
|---|---|
| `paper/fig_exposure_reference.pdf` | the figure as it appears in v11 — supplied, read-only |
| `figures/fig_exposure.pdf` | what this command produces |

Compare the two rather than replacing one with the other. Without `FIG_DIR` the
script writes to its own default directory, which is how a reference PDF gets
clobbered.

`fig_exposure()` reads `results/data_mtpl_r1.npz` and concatenates its training
and test arrays, so the figure covers all 677,991 prepared policies.

> **Not freshly regenerated in the present review.** The caption's quantities and
> the three band frequencies in the citing paragraph were recomputed from the
> data and agree. The plotted curve itself was not redrawn and compared against
> the reference PDF.

## 3. Table 2 — predictive counts (`tab:tail`)

**Regeneration from saved outputs.** The table is stored nowhere: it is an
aggregation over 87–100 leaf rows per model per split. No model is fitted.

```sh
python3 - <<'PY'
import pandas as pd, numpy as np
MODELS = ["Poisson", "NB1-common", "PIG1-conj", "PIG1-frozen"]
EXP = ["te_exp0", "te_exp1", "te_exp2", "te_exp3p"]
OBS = ["te_obs0", "te_obs1", "te_obs2", "te_obs3p"]
g = [pd.read_csv(f"results/leafwise_data_v5_{t}.csv").groupby("model")[EXP + OBS].sum()
     for t in ("r1", "r2", "r3")]
print("Observed   ", [round(x) for x in np.mean([s.loc["Poisson", OBS].values for s in g], 0)])
for m in MODELS:
    print(f"{m:11s}", [round(x) for x in np.mean([s.loc[m, EXP].values for s in g], 0)])
PY
```

Each model's counts come from a chain held at **that model's own selected
partition** (26–38 leaves), which is what v11's caption states. The observed row
is identical across models within a split, as it must be.

## 4. Table 3 — common-partition score comparisons (`tab:score-comparisons`)

**Regeneration from saved outputs.** The values are stored directly; the only
work is selecting the common-partition rows and rescaling.

```sh
python3 - <<'PY'
import pandas as pd
PAIRS = [("PIG1-conj","NB1-leaf"), ("PIG1-common","NB1-common"),
         ("PIG2-conj","PIG1-conj"), ("NB1-leaf","NB1-common"),
         ("PIG1-conj","PIG1-common"), ("NB1-leaf","NB1"),
         ("PIG1-conj","PIG1-frozen")]
P = {t: pd.read_csv(f"results/pairwise_data_v5_{t}.csv").query("tree == 'common'")
     for t in ("r1", "r2", "r3")}
for a, b in PAIRS:
    out = []
    for t in ("r1", "r2", "r3"):
        d = P[t]
        r, s = d[(d.model_a == a) & (d.model_b == b)], 1
        if not len(r):
            r, s = d[(d.model_a == b) & (d.model_b == a)], -1
        out.append(f"{s*float(r.delta_logscore.iloc[0])*1e4:.3f} ({s*float(r.z.iloc[0]):.2f})")
    print(f"{a} - {b:12s} " + "  ".join(out))
PY
```

Conventions, all confirmed against `code/run_data.py`:

- `delta_logscore = mean logpred(model_a) − mean logpred(model_b)`, and
  `nll_pp = −lp.mean()`, so a **positive** value means the first model scores
  better — the caption's "improvement of the first model over the second".
- The tabulated value is `delta_logscore × 10⁴`: units of \(10^{-4}\) nats per
  policy.
- `se` is the standard deviation over bootstrap resamples of the test policies
  within the split; `z = delta / se`.
- `tree == "common"` rows come from a chain held at the single Poisson-derived
  partition built once per split and passed unchanged to every model. Within a
  split every model sees the same learning policies, the same test policies and —
  because one index vector is drawn per resample and applied to all models — the
  same resampled test policies.

Swap `r1,r2,r3` for `fy1,fy2,fy3` for the full-year statement.

## 5. Inline portfolio numbers

**Data-only calculation.** Exposure bands, the root moment estimate, the 40-bin
decomposition and the full-year estimate.

```sh
python3 code/portfolio_numbers.py
```

The fitted-total ratios and the leaf counts come from the saved summaries:

```sh
python3 -c "
import pandas as pd
d = pd.concat([pd.read_csv(f'results/results_data_v5_{t}.csv') for t in ('r1','r2','r3')])
print('leaves', d.n_leaves.min(), '-', d.n_leaves.max())
for lab, ms in [('Poisson + five integrated-shape',
                 ['Poisson','NB1-common','NB1-leaf','PIG1-common','PIG1-conj','PIG2-conj']),
                ('NB1', ['NB1']), ('PIG1-frozen', ['PIG1-frozen'])]:
    v = d[d.model.isin(ms)].balance_portfolio
    print(f'{lab:32s} {v.min():.4f} - {v.max():.4f}')"
```

and the same over `results_data_v5_fy{1,2,3}.csv` for the full-year ratios.

---

## 6. Optional: a fresh portfolio fit — **do not run this to reproduce a table**

Nothing above needs it. It is documented so the saved outputs can be
re-derived from scratch if someone chooses to.

**Expected runtime: about 3.5–4 hours per replication at three workers.** Six
replications (three portfolio, three full-year) is therefore roughly **21–24
hours**, plus about **80 minutes per replication** if the Poisson seed trees are
rebuilt — see the caveat below, which applies to anyone starting from this
archive.

The driver is `code/run_reps_v5.sh`; it was the script that produced the saved
outputs. To run one replication directly with the exact settings it used:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
       PYTHONPATH="$PWD/code" PYTHONDONTWRITEBYTECODE=1

# (a) the data split for replication r (r = 1, 2, 3); MTPL_SEED = 100 + r
MTPL_CSV="$MTPL_CSV" MTPL_NPZ=data_mtpl_r1.npz MTPL_SEED=101 MTPL_SUBSET=all \
  python3 code/prepare_data.py

# (b) the fit; SEED = 20260910 + r
MTPL_NPZ=data_mtpl_r1.npz SEED=20260911 OUT_TAG=_v5_r1 PRIOR_MEAN_FROM_ROOT=0 \
  SWEEPS=800 RESTARTS=2 PP_SWEEPS=800 LADDER_DIC_SWEEPS=300 \
  MIN_NODE=1000 WORKERS=3 \
  python3 code/run_data.py
```

Settings, as recorded in the run log of the saved outputs:

| | |
|---|---|
| leaf models | 8 |
| size priors | 3, 4, 5, 6, 7, 8 (six rungs) |
| sweeps × restarts | 800 × 2 |
| posterior-predictive sweeps | 800 |
| ladder marginal-DIC sweeps | 300 |
| minimum leaf size | 1,000 |
| maximum depth | 8 |
| candidate cutpoints | 100 per covariate |
| bootstrap resamples | 2,000 |
| chain seed | 20260910 + replication |
| split seed | 100 + replication |
| full-year subset | `MTPL_SUBSET=fullyear`, tags `_v5_fy1`…`_v5_fy3` |

Outputs are written to the working directory as `results_data<TAG>.csv`,
`leafwise_data<TAG>.csv`, `pairwise_data<TAG>.csv`, `trees_data<TAG>.txt` and
`logpred_data<TAG>.npz`, with per-model checkpoints under
`checkpoint_v5<TAG>/`.

### Caveat: the Poisson seed trees are not in this archive

`run_reps_v5.sh` reuses the Poisson seed trees from an earlier run's
`checkpoint_<tag>/seeds.pkl` (sha256 `ca58b8d20eca8dca…`, recorded in the run
log). **That file is not shipped here.** Starting from this archive they must be
rebuilt, which the driver does automatically when the checkpoint is absent, at
about 80 minutes per replication.

The original run reused them deliberately: the Poisson evidence does not read the
latent state, and the trees are deterministic given `SEED`, so a rebuild should
give the same trees. That expectation was **not tested in the present review**,
and it is the one place where a fresh fit from this archive could diverge from
the saved outputs for a reason that is not the sampler.

### Not run here

No fit, no chain, no test suite was executed while assembling this archive. The
test suite in `code/tests/` carries the appendix's implementation-validation
statements; `OUTPUT_MAP.md` maps each statement to its test and records that
none was run.
