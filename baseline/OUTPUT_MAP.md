# Every retained output in v11, mapped

The manuscript is supplied separately. This map records the v11 numerical
outputs also retained in v12; no manuscript source is bundled in this archive.

**Status key.** *Verified* — recomputed from the underlying data or from the
per-leaf / per-policy saved outputs and found to agree. *Partly verified* — some
components checked, one named component not. *Not re-derived* — the artefact
exists and its inputs are identified, but it was not regenerated here.

**Kind key.** *fresh* — computed from scratch, no stored input. *data-only* —
from the prepared portfolio, no model output. *regeneration* — from the stored
results of the original fit, no model refitted. No entry below required a fresh
model fit.

---

## Tables and figure

| v11 output | Script | Input | Kind | Status |
|---|---|---|---|---|
| Table 1 `tab:fixed-counts` | `paper/minimal_counts.py` (`RUN.md` §1) | none | fresh | verified — independently checked by the authors; deterministic, no fitting or simulation |
| Figure 1 `fig:exposure` | `code/make_figures_v3.py`, `fig_exposure()` (`RUN.md` §2) | `results/data_mtpl_r1.npz` | data-only | **not re-derived** — see below |
| Table 2 `tab:tail` | aggregation in `RUN.md` §3 | `results/leafwise_data_v5_r{1,2,3}.csv` | regeneration | **verified — every cell** |
| Table 3 `tab:score-comparisons` | selection in `RUN.md` §4 | `results/pairwise_data_v5_r{1,2,3}.csv`, rows `tree=="common"` | regeneration | **verified — all 21 entries** |

### Table 2, cell by cell

Recomputed by summing `te_obs*` / `te_exp*` over 87–100 leaf rows per model per
split and averaging over the three splits.

| | 0 | 1 | 2 | 3+ | printed |
|---|---:|---:|---:|---:|---|
| Observed | 65296.67 | 2360.67 | 132.33 | 9.33 | 65297, 2361, 132, 9 ✓ |
| Poisson | 65257.19 | 2448.20 | 89.63 | 3.98 | 65257, 2448, 90, 4 ✓ |
| NB1-common | 65309.50 | 2343.61 | 133.01 | 12.88 | 65310, 2344, 133, 13 ✓ |
| PIG1-conj | 65317.63 | 2323.25 | 143.20 | 14.92 | 65318, 2323, 143, 15 ✓ |
| PIG1-frozen | 65583.98 | 1744.07 | 291.10 | 179.85 | 65584, 1744, 291, 180 ✓ |

Caption ranges verified: observed 2-claim counts 140 / 120 / 137 across splits
("120 to 140"), 3+ counts 12 / 7 / 9 ("7 to 12"); 67,799 test policies per split.

**Partition, confirmed in the code.** `exp_counts` and `obs_counts` come from
`fixed_tree_chain(lm, best.tree, …)` — each model's own ladder-selected tree. The
common-partition chain is run in the same function but its counts are discarded.
v11's caption now states this.

### Table 3, all 21 entries

| Comparison | Split 1 | Split 2 | Split 3 |
|---|---|---|---|
| PIG1-conj − NB1-leaf | 0.186856 (0.994) | 0.223591 (1.213) | 0.109965 (0.663) |
| PIG1-common − NB1-common | 0.243279 (1.822) | 0.143868 (1.107) | 0.207568 (1.899) |
| PIG2-conj − PIG1-conj | 1.399097 (1.337) | 1.415604 (1.378) | 1.384486 (1.497) |
| NB1-leaf − NB1-common | 2.034709 (2.538) | 2.295306 (2.378) | 2.957797 (3.601) |
| PIG1-conj − PIG1-common | 1.978285 (2.374) | 2.375029 (2.420) | 2.860194 (3.380) |
| NB1-leaf − NB1 | 55.332102 (12.002) | 66.499031 (14.930) | 64.052964 (14.018) |
| PIG1-conj − PIG1-frozen | 32.437518 (9.567) | 39.482578 (12.581) | 38.263820 (11.701) |

Every printed value matches to better than \(5\times10^{-4}\) in the tabulated
units and every z to better than 0.005. Sign, units and the standard-error
definition were checked against `run_data.py` and match the caption. The
partition, learning policies, test policies and bootstrap resamples are shared
across models within a split — the claim v11 now makes explicitly — because
`common_tree` is one object built per split and passed unchanged, `load()`
returns one set of arrays per split, and one index vector is drawn per resample
and applied to every model.

### Figure 1 — why it is marked not re-derived

Every quantity in the caption and in the citing paragraph was recomputed from the
prepared data and agrees: 13,603 records under four days at 1.0272 per
policy-year; 17,651 records of four to eleven days at 0.3023; 169,340 full-year
records at 0.0547; full-year records are 25.0% of policies and 47.3% of total
exposure. **The plotted curve itself was not redrawn and compared** — regenerating
the figure was outside the scope of the present review. The supplied reference is
`paper/fig_exposure_reference.pdf` (dated 2026-09-12); `RUN.md` §2 writes a
regenerated copy to `figures/` so the two can be compared side by side without
either overwriting the other.

---

## Inline numerical claims

All recomputed independently from `freMTPL2freq.csv` or from the saved summaries,
not copied from an existing summary table.

| Claim in v11 | Recomputed | Source | Status |
|---|---|---|---|
| 677,991 policies; 26,405 claims | 677,991; 26,405 | data | verified |
| caps affect 8 and 1,224 policies | 8; 1,224 | data | verified |
| mean exposure 0.53; frequency 0.074; 3.7% with a claim | 0.5285; 0.0737; 3.68% | data | verified |
| 13,600 records under four days at 1.03/year | 13,603; 1.0272 | data | verified |
| **17,651** records of four to eleven days at 0.30 | 17,651; 0.3023 | data | verified (corrected in v11) |
| 169,340 full-year records at 0.055 | 169,340; 0.0547 | data | verified |
| full-year = a quarter of policies, about half of exposure | 25.0%; 47.3% | data | verified |
| root \(D_n = 0.054\), \(\widehat\tau = 0.053\) | 0.0537; 0.0535 | data | verified |
| 40-bin terms 0.0450, **0.00047**, 0.0022 at \(\tau=1.5\) | 0.0450; 0.00047; 0.0022 | data | verified (precision corrected in v11) |
| "about nine tenths of the denominator" | sum / \(D_n\) = 0.889 | data | verified |
| full-year moment estimate 1.46; covariance term vanishes | 1.455; covariance = −0.0 | data | verified |
| three seeded 90/10 splits: 610,192 / 67,799; overlap about a tenth | 610,192 / 67,799; 9.9–10.1% | split files | verified |
| selection over six size priors | `SIZE_PRIORS_DATA` has 6 rungs | `code/run_data.py` | verified |
| 26–38 leaves | 26–38 over the three splits | `results/results_data_v5_r*` | verified |
| **leaf-median posterior shapes between 1.2 and 1.9** | PIG1-common 1.24, NB1-common 1.40, PIG1-conj 1.44, NB1-leaf 1.59, PIG2-conj 1.90 | `results/leafwise_data_v5_r*` | verified (replaced "near 1.5" in v11) |
| fitted-total ratio 1.001–1.008, Poisson + five integrated-shape | 1.0007–1.0077 | `results/results_data_v5_r*` | verified (both ends round to the quoted values) |
| 1.060–1.066, NB1 | 1.0601–1.0663 | same | verified |
| 1.168–1.174, PIG1-frozen | 1.1684–1.1737 | same | verified |
| **full-year: all eight ratios between 1.002 and 1.003** | 1.0018–1.0034 | `results/results_data_v5_fy*` | verified (corrected in v11) |
| all eight models refitted on the full-year subset | eight models present, 18–26 leaves | `results/results_data_v5_fy*` | verified |
| **full-year frozen-shape deficit not detected: −0.6 to +0.1, \|z\| ≤ 0.95** | PIG1-conj − PIG1-frozen: −0.10, −0.34, −0.58 (z = −0.16, −0.39, −0.95); NB1-leaf − NB1: +0.08, −0.38, −0.53 (z = 0.12, −0.43, −0.85) | `results/pairwise_data_v5_fy*` | verified (narrowed in v11) |
| Discussion: limiting renewal factors differ by about 8–27% for shape 2 to 1/2 | \(1+1/\{(\tau+1)(\tau+2)\}\) gives 8.3% at \(\tau=2\), 26.7% at \(\tau=0.5\) | closed form in `cor:pig-nb` | verified |
| truncation excludes approximately \(5\times10^{-5}\) of the prior mass | Gam(2,1) mass outside \([10^{-2},10^4]\) = \(4.967\times10^{-5}\) | closed form | verified |

The split-variable list ("mainly divided by bonus–malus, driver age, area and
vehicle age") was **removed** in v11 rather than replaced. By frequency of
internal split rules across the three splits and all eight models, `Area` ranked
eighth at 6.4%, below `VehBrand` 9.8%, `Region` 9.3%, `logDensity` 7.8% and
`VehGas` 7.5%; only a different and unstated ranking criterion could have put it
in the first four. Removing it is the right call and nothing now depends on it.

---

## Implementation-validation statements (appendix, *Numerical verification*)

These describe the test suite. **The tests were not run in this review** — that
was out of scope. Each statement is mapped to the test that carries it, and the
mapping was read from the test files.

| Statement | Test | Status |
|---|---|---|
| "the eight PIG combinations of shape treatment, refreshment and exposure convention" | `code/tests/test_mcmc.py::test_getting_it_right_pig`, parametrised over exposure {rate, shape} × tau_mode {conjugate, common} × tau_update {gibbs, marginal} = exactly 8 | mapping verified; not run |
| "also cover the common and leaf-specific negative binomial and Poisson models" | `test_getting_it_right_nb_common`, `test_getting_it_right_nb_leaf`, `test_getting_it_right_poisson` | mapping verified; not run |
| "the tree kernel is checked against exact enumeration on a small tree space" | `test_tree_posterior_matches_exact_enumeration` — enumerates every valid tree and asserts the chain stays inside it | mapping verified; not run |
| "bounded integrals against independent high-precision references" | `code/tests/test_leaves.py`, `code/tests/test_truncation.py` — scipy `quad`/`dblquad` at `epsabs=1e-14` | mapping verified; not run |
| "regression checks cover consistency of stored evidence after latent updates, shared-shape parameter counting, and support-respecting integrals, means and draws" | `code/tests/test_regressions_v5.py::test_cur_ev_stays_consistent_after_steps`, `::test_common_shape_is_one_parameter_for_the_whole_tree`, `::test_pig_common_shape_is_also_one_parameter`; `code/tests/test_truncation.py::test_gamma_in_range_raises_rather_than_clipping` | mapping verified; not run |
| "Across 25 reference cases with \(n\in\{3,5,20,200,5{,}000\}\), the computed log-evidence agreed with an adaptive-quadrature reference to within \(10^{-7}\)" | the \(n\) set appears verbatim in `code/tests/test_leaves.py`; the 25-case scope was established by the authors | **partly verified** — the \(n\) set is confirmed by inspection; the 25-case count and the \(10^{-7}\) tolerance were verified by the authors, not re-checked here |

---

## Not applicable to v11

The archived simulation grid was removed from the manuscript. Its artefact
(`results_full.csv`) is not reproducible from any code state on disk, which is
documented in `V10_CHECK.md`; no retained v11 result depends on it, and nothing
in this folder references it.

---

## Verification limitations, in one place

1. **Figure 1's curve was not redrawn.** Its caption quantities and the three
   band frequencies were recomputed from the data and agree; the plot was not
   regenerated and compared. `RUN.md` §2 gives the command and keeps the
   regenerated copy separate from the reference PDF.
2. **No test was run.** The appendix's implementation-validation statements are
   mapped to named tests by inspection of `code/tests/`; none was executed.
3. **The 10⁻⁷ / 25-case quadrature statement is partly verified here.** The
   \(n\) set is confirmed by inspection; the case count and the tolerance rest
   on the authors' check.
4. **No fresh model fit was performed.** Every table and number above is a
   regeneration from the saved outputs of the original run, or a data-only or
   closed-form calculation. `RUN.md` §6 documents the fit; it was not run.
5. **The Poisson seed trees used by the original run are not in this archive.**
   A fresh fit must rebuild them. They are expected to come out identical — they
   are deterministic given the seed and the Poisson evidence does not read the
   latent state — but that was not tested here. `RUN.md` §6 records it.
6. **The analysed CSV is identified, not shipped.** Byte-level identification is
   by SHA-256 in `DATA.md`; content-level identification, which is the one that
   matters for the positional split indices, is `splits/verify_data.py`.
