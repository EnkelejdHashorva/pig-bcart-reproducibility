"""Compute the two adjacent-count checks on the archived common partitions."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd


def predictive_mass(training, test_exposures, model, engine, grids):
    hist = training[[f"n{i}" for i in range(5)]].to_numpy()
    exposure = training.exposure.to_numpy()
    cases = hist.sum(axis=1)
    claims = (hist @ np.arange(5)).sum()
    frequency, grid_weights, log_shape, intervals = grids(
        claims / (exposure @ cases), claims, fine=True)
    # Default truncated Gamma(2,1) shape prior begins at 10^-2.
    log_shape = log_shape[2*intervals:]
    shape = np.exp(log_shape)
    likelihood = np.empty((len(shape), len(frequency)))
    grouped = np.ascontiguousarray(np.column_stack([cases, hist]), dtype=float)
    is_nb = int(model == "NB")
    engine[0](is_nb, len(cases), len(frequency), len(shape),
              exposure, grouped, frequency, shape, likelihood)
    log_weights = (likelihood + (np.log(frequency) - frequency + np.log(grid_weights))[None, :]
                   + (2*log_shape - shape)[:, None])
    weights = np.exp(log_weights-log_weights.max())
    weights[[0, -1]] /= 2
    weights /= weights.sum()
    pmf = np.zeros((len(test_exposures), 5))
    engine[1](is_nb, len(test_exposures), len(frequency), len(shape),
              test_exposures, frequency, shape, weights, pmf)
    return pmf


def tree_summary(prior):
    sys.path.insert(0, str(prior.resolve()))
    from sensitivity import grids, native_likelihood

    counts = pd.read_csv(prior / "counts_by_leaf.csv.gz", float_precision="round_trip")
    reference = pd.read_csv(prior / "posterior_leaves.csv")
    default = reference[(reference.a == 2) & (reference.b == 1) & (reference.lower == .01)]
    check = default.set_index(["split", "leaf", "model"]).test_nll_sum
    result = []
    with tempfile.TemporaryDirectory() as directory:
        engine = native_likelihood(directory)
        for (split, leaf), frame in counts.groupby(["split", "leaf"]):
            train = frame[frame["sample"] == "train"].sort_values("exposure")
            test = frame[frame["sample"] == "test"].sort_values("exposure")
            exposure = np.ascontiguousarray(test.exposure.to_numpy())
            hist = test[[f"n{i}" for i in range(5)]].to_numpy()
            for model in ("NB", "PIG"):
                p = predictive_mass(train, exposure, model, engine, grids)
                np.testing.assert_allclose(-(hist*np.log(p)).sum(),
                                           check.loc[split, leaf, model], rtol=1e-9)
                for r in (1, 2):
                    cases = hist[:, r] + hist[:, r+1]
                    q = p[:, r+1] / (p[:, r] + p[:, r+1])
                    result.append(dict(split=split, lower=r, model=model.lower()+"_tree",
                                       eligible=cases.sum(), observed=hist[:, r+1].sum(),
                                       expected=cases @ q))
    return pd.DataFrame(result).groupby(["split", "lower", "model"], as_index=False).sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gam_csv", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prior", type=Path, default=Path(__file__).resolve().parents[1]/"prior_sensitivity")
    args = parser.parse_args()
    trees = tree_summary(args.prior)
    gam = pd.read_csv(args.gam_csv)
    all_models = pd.concat([gam, trees], ignore_index=True)
    rows = []
    for (split, lower), frame in all_models.groupby(["split", "lower"]):
        models = frame.set_index("model", verify_integrity=True)
        assert len(models) == 4 and models.eligible.nunique() == models.observed.nunique() == 1
        row = dict(split=split, lower=lower, eligible=int(models.eligible.iloc[0]),
                   observed=int(models.observed.iloc[0]))
        for model in ("poisson_gam", "nb_gam", "nb_tree", "pig_tree"):
            row[model] = models.loc[model, "expected"]
        row["poisson_gam_fixed_fit_sd"] = models.loc["poisson_gam", "fixed_fit_sd"]
        rows.append(row)
    assert len(rows) == 6
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
