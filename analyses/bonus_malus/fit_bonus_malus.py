"""Matched PIG/NB within-leaf bonus--malus calculation for the revised manuscript.

Uses the original prepared French portfolio splits and the published common
Poisson partitions. Fits each family once with and once without a common slope.
These are joint posterior modes, not parameter-integrated predictive fits.
"""

import argparse
import json
import csv
from pathlib import Path

import numpy as np
import pandas as pd


SHAPE_STEP = 4e-4
SHAPE_MIN, SHAPE_MAX = 0.01, 1e4


def sequence_checksum(values):
    """Same order-sensitive IDpol check as baseline/splits/seq_checksum.py."""
    modulus, multiplier, value = 2147483647, 131, 0
    for item in values:
        for byte in str(item).encode("utf-8"):
            value = (value * multiplier + byte) % modulus
        value = (value * multiplier + 10) % modulus
    return str(value)


def load_public_csv(path, archive):
    frame = pd.read_csv(path)
    frame.columns = [column.strip() for column in frame.columns]
    frame["ClaimNb"] = pd.to_numeric(frame["ClaimNb"], errors="coerce").fillna(0).clip(upper=4)
    frame["Exposure"] = pd.to_numeric(frame["Exposure"], errors="coerce").clip(upper=1)
    frame = frame.loc[frame.Exposure > 0].reset_index(drop=True).copy()
    for column, cap in (("VehAge", 20), ("DrivAge", 90), ("BonusMalus", 150)):
        frame[column] = frame[column].clip(upper=cap)
    frame["Area"] = frame.Area.astype(str).str.strip().str.upper().map(
        {c: i + 1 for i, c in enumerate("ABCDEF")}
    )
    frame["VehGas"] = (frame.VehGas.astype(str).str.strip().str.strip('"').str.lower()
                       == "diesel").astype(float)
    frame["logDensity"] = np.log(frame.Density.astype(float))
    if len(frame) != 677991 or frame[["Area", "logDensity"]].isna().any().any():
        raise ValueError("Unexpected French portfolio release or missing covariates")
    fingerprints = {item["tag"]: item for item in csv.DictReader(
        (archive / "splits" / "split_fingerprints.csv").open()
    )}
    identifiers = frame.IDpol.astype("int64").astype(str).to_numpy()
    whole_checksum = sequence_checksum(identifiers)
    for split in (1, 2, 3):
        reference = fingerprints[f"r{split}"]
        if whole_checksum != reference["prepared_idpol_checksum"]:
            raise ValueError("Policy ID or row order differs from archived data fingerprints")
    return frame, identifiers, fingerprints


def prepare_from_csv(frame, identifiers, fingerprints, archive, split, features):
    rows = pd.read_csv(archive / "splits" / f"split_r{split}_test_rows.csv.gz")
    test_indices = rows.test_row.to_numpy(dtype=int) - 1
    if (len(test_indices) != 67799 or len(np.unique(test_indices)) != len(test_indices)
            or test_indices.min() < 0 or test_indices.max() >= len(frame)):
        raise ValueError(f"Invalid archived split indices for split {split}")
    reference = fingerprints[f"r{split}"]
    test_frame = frame.iloc[test_indices]
    if (sequence_checksum(identifiers[test_indices]) != reference["test_idpol_checksum"]
            or int(test_frame.ClaimNb.sum()) != int(reference["test_claims"])
            or f"{test_frame.Exposure.sum():.6f}" != reference["test_exposure"]):
        raise ValueError(f"Test policy fingerprint/claim/exposure mismatch on split {split}")
    training = np.ones(len(frame), dtype=bool)
    training[test_indices] = False
    tr, te = frame.loc[training].copy(), test_frame.copy()
    for column in ("VehBrand", "Region"):
        group = tr.groupby(column, observed=True).apply(
            lambda records: records.ClaimNb.sum() / records.Exposure.sum(),
            include_groups=False,
        )
        rank = {level: i + 1.0 for i, level in enumerate(group.sort_values().index)}
        tr[column] = tr[column].map(rank)
        te[column] = te[column].map(rank).fillna(np.median(list(rank.values())))
    if tr[features].isna().any().any() or te[features].isna().any().any():
        raise ValueError("One or more rating factors could not be encoded")
    return dict(features=np.array(features),
                Xtr=tr[features].to_numpy(dtype=float),
                Ntr=tr.ClaimNb.to_numpy(dtype=int),
                vtr=tr.Exposure.to_numpy(dtype=float),
                Xte=te[features].to_numpy(dtype=float),
                Nte=te.ClaimNb.to_numpy(dtype=int),
                vte=te.Exposure.to_numpy(dtype=float))


def classify(matrix, tree):
    """Assign rows to leaves, numbered in ascending terminal-node order."""
    node = np.zeros(len(matrix), dtype=int)
    for i, left in enumerate(tree["left"]):
        if left >= 0:
            indices = np.flatnonzero(node == i)
            node[indices] = np.where(
                matrix[indices, tree["feature"][i]] < tree["cut"][i],
                left, tree["right"][i],
            )
    terminals = np.flatnonzero(np.asarray(tree["left"]) == -1)
    labels = np.searchsorted(terminals, node)
    if np.any(labels >= len(terminals)) or np.any(terminals[labels] != node):
        raise ValueError("Tree traversal ended at a nonterminal node")
    return labels, terminals


def mass_derivatives(y, leaf, exposure, x, tau, beta, family):
    """Log count mass, its mean log-rate score and negative second derivative."""
    mean = exposure * np.exp(beta[leaf] + beta[-1] * x)
    if family == "NB":
        log_mass = -tau * np.log1p(mean / tau)
        ratio = np.log(mean) - np.log(tau + mean)
        for k in range(1, 5):
            log_mass += np.where(
                y >= k, np.log(tau + k - 1) - np.log(k) + ratio, 0.0
            )
        score = tau * (y - mean) / (tau + mean)
        curvature = mean * tau * (tau + y) / (tau + mean) ** 2
        return log_mass, score, curvature, mean

    if family != "PIG":
        raise ValueError(f"Unknown family: {family}")
    root = np.sqrt(1 + 2 * mean / tau)
    log_mass = -2 * mean / (1 + root)  # log p_0
    first_ratio = mean / root           # p_1 / p_0
    previous_ratio = first_ratio
    next_term = np.where(y == 0, first_ratio, 0.0)
    second_term = np.zeros_like(next_term)
    log_mass += np.where(y >= 1, np.log(first_ratio), 0.0)
    # Ratios p_k/p_(k-1), including p_5/p_4 for the derivative at y=4.
    for k in range(2, 6):
        ratio = ((2 * k - 3) * mean / (tau + 2 * mean)
                 + first_ratio**2 / ((k - 1) * previous_ratio)) / k
        if k <= 4:
            log_mass += np.where(y >= k, np.log(ratio), 0.0)
        next_term = np.where(y == k - 1, k * ratio, next_term)
        second_term = np.where(
            y == k - 2, (k - 1) * k * previous_ratio * ratio, second_term
        )
        previous_ratio = ratio
    score = y - next_term
    curvature = next_term + next_term**2 - second_term
    return log_mass, score, curvature, mean


def grouped_training(y, leaf, exposure, x):
    cells = pd.DataFrame(dict(y=y, leaf=leaf, exposure=exposure, x=x))
    cells = cells.groupby(["leaf", "exposure", "x", "y"], sort=False).size()
    cells = cells.rename("weight").reset_index()
    return (cells.y.to_numpy(dtype=int), cells.leaf.to_numpy(dtype=int),
            cells.exposure.to_numpy(), cells.x.to_numpy(),
            cells.weight.to_numpy(dtype=float))


def objective(data, parameter, family, free=True, derivatives=True):
    y, leaf, exposure, x, weight = data
    n_leaf = (len(parameter) - 1) // 2
    rho, log_shape, slope = (parameter[:n_leaf],
                             parameter[n_leaf:-1], parameter[-1])
    shape = np.exp(log_shape)
    prior = -np.exp(rho).sum() + (log_shape - shape).sum() - slope**2 / 2
    beta = np.r_[rho, slope]
    mid, score, mean_curvature, _ = mass_derivatives(
        y, leaf, exposure, x, shape[leaf], beta, family
    )
    value = np.sum(mid * weight) + prior
    if not derivatives:
        return value

    top, score_top, _, _ = mass_derivatives(
        y, leaf, exposure, x, shape[leaf] * np.exp(SHAPE_STEP), beta, family
    )
    bottom, score_bottom, _, _ = mass_derivatives(
        y, leaf, exposure, x, shape[leaf] * np.exp(-SHAPE_STEP), beta, family
    )
    shape_score = weight * (top - bottom) / (2 * SHAPE_STEP)
    shape_curvature = -weight * (top + bottom - 2 * mid) / SHAPE_STEP**2
    cross_curvature = -weight * (score_top - score_bottom) / (2 * SHAPE_STEP)
    bin_leaf = lambda values: np.bincount(leaf, weights=values, minlength=n_leaf)
    gradient = np.r_[bin_leaf(weight * score) - np.exp(rho),
                     bin_leaf(shape_score) + 1 - shape,
                     np.sum(x * weight * score) - slope]
    hessian = np.diag(np.r_[bin_leaf(weight * mean_curvature) + np.exp(rho),
                            bin_leaf(shape_curvature) + shape,
                            np.sum(x**2 * weight * mean_curvature) + 1])
    indices = np.arange(n_leaf)
    hessian[indices, n_leaf + indices] = bin_leaf(cross_curvature)
    hessian[n_leaf + indices, indices] = hessian[indices, n_leaf + indices]
    hessian[indices, -1] = bin_leaf(x * weight * mean_curvature)
    hessian[-1, indices] = hessian[indices, -1]
    hessian[n_leaf + indices, -1] = bin_leaf(x * cross_curvature)
    hessian[-1, n_leaf + indices] = hessian[n_leaf + indices, -1]
    if not free:
        gradient[-1] = 0
        hessian[-1, :] = hessian[:, -1] = 0
        hessian[-1, -1] = 1
    return value, gradient, hessian


def maximize(data, initial, family, free):
    parameter = initial.copy()
    for iteration in range(90):
        value, gradient, hessian = objective(data, parameter, family, free)
        scale = np.sqrt(np.maximum(1, np.abs(np.diag(hessian))))
        scaled_hessian = hessian / scale[:, None] / scale[None, :]
        lowest = np.linalg.eigvalsh(scaled_hessian)[0]
        ridge = max(0, 0.05 - lowest)
        delta = np.linalg.solve(
            scaled_hessian + ridge * np.eye(len(parameter)), gradient / scale
        ) / scale
        residual = np.max(np.abs(gradient) / scale)
        if residual < 1e-6:
            return parameter, iteration, float(residual)
        for step in range(16):
            proposal = parameter + delta / 2**step
            shape = np.exp(proposal[(len(parameter) - 1)//2:-1])
            if shape.min() < SHAPE_MIN or shape.max() > SHAPE_MAX:
                continue
            target = value + min(1e-4 * (gradient @ delta) / 2**step, 1e-5) - 1e-9
            if objective(data, proposal, family, free, False) >= target:
                parameter = proposal
                break
        else:
            raise ArithmeticError(f"{family} Newton line search failed at {iteration}")
    raise ArithmeticError(f"{family} Newton iteration limit reached")


def projection_after_two(mean, shape, family):
    """Expected next-year count conditional on two past claims, both full years."""
    if family == "NB":
        return mean * (shape + 2) / (shape + mean)
    root = np.sqrt(1 + 2 * mean / shape)
    ratio1 = mean / root
    ratio2 = (mean / (shape + 2 * mean) + ratio1) / 2
    ratio3 = (3 * mean / (shape + 2 * mean)
              + ratio1**2 / (2 * ratio2)) / 3
    return 3 * ratio3  # 3 p_3/p_2, with one further year at the same intensity


def run_split(split, prepared_dir, tree_spec, leaf_table, from_csv=None):
    if from_csv is None:
        path = prepared_dir / f"data_mtpl_r{split}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing prepared split {path}; see README.md")
        with np.load(path, allow_pickle=True) as prepared:
            data = {key: prepared[key] for key in
                    ("features", "Xtr", "Xte", "Ntr", "Nte", "vtr", "vte")}
    else:
        frame, identifiers, fingerprints, archive = from_csv
        data = prepare_from_csv(frame, identifiers, fingerprints, archive, split,
                                tree_spec["features"])
    features = list(data["features"])
    if features != tree_spec["features"]:
        raise ValueError(f"Feature order differs on split {split}")
    bonus_column = features.index("BonusMalus")
    x_train, x_test = data["Xtr"], data["Xte"]
    y_train, y_test = data["Ntr"], data["Nte"]
    v_train, v_test = data["vtr"], data["vte"]
    if y_train.max() > 4 or y_test.max() > 4 or np.any(v_test <= 0):
        raise ValueError("Prepared data do not have expected capped counts/exposures")
    common_tree = tree_spec["splits"][str(split)]
    leaf_train, nodes = classify(x_train, common_tree)
    leaf_test, _ = classify(x_test, common_tree)
    K = len(nodes)
    centers = (np.bincount(leaf_train, weights=v_train * x_train[:, bonus_column], minlength=K)
               / np.bincount(leaf_train, weights=v_train, minlength=K))
    centered_train = (x_train[:, bonus_column] - centers[leaf_train]) / 10
    centered_test = (x_test[:, bonus_column] - centers[leaf_test]) / 10
    training = grouped_training(y_train, leaf_train, v_train, centered_train)
    test = (y_test.astype(int), leaf_test, v_test, centered_test)
    higher_bonus = centered_test > 1e-8
    two_claim_full_year = (y_test == 2) & (v_test == 1)
    result = {"split": split, "leaf_count": K,
              "above_leaf_mean_bonus": {"policies": int(higher_bonus.sum()),
                                        "observed_claims": int(y_test[higher_bonus].sum())},
              "two_claim_full_year_policies": int(two_claim_full_year.sum()),
              "families": {}}
    for family in ("PIG", "NB"):
        prior = leaf_table.query("split == @split and model == @family and a == 2 and b == 1 and lower == 0.01")
        prior = prior.sort_values("leaf")
        if len(prior) != K or not np.array_equal(prior.leaf.to_numpy(), np.arange(K)):
            raise ValueError(f"Missing default shape-prior rows: split {split}, {family}")
        if not np.array_equal(prior.tree_node.to_numpy(), nodes):
            raise ValueError(f"Leaf-node numbering mismatch on split {split}, {family}")
        for label, actual, reported in (
            ("training size", np.bincount(leaf_train, minlength=K), prior.n.to_numpy()),
            ("training claims", np.bincount(leaf_train, weights=y_train, minlength=K), prior.claims.to_numpy()),
            ("training exposure", np.bincount(leaf_train, weights=v_train, minlength=K), prior.exposure.to_numpy()),
            ("test size", np.bincount(leaf_test, minlength=K), prior.test_n.to_numpy()),
        ):
            try:
                np.testing.assert_allclose(actual, reported, rtol=1e-9, atol=1e-5)
            except AssertionError as exc:
                raise ValueError(f"{label} differs from published partitions for {family} split {split}") from exc
        start = np.r_[np.log(prior.new_rate.to_numpy()),
                      np.log(prior.shape_med.to_numpy()), 0.0]
        flat, flat_steps, flat_residual = maximize(training, start, family, free=False)
        slope, slope_steps, slope_residual = maximize(training, flat, family, free=True)
        predictions = {}
        for name, parameter in (("flat", flat), ("slope", slope)):
            tau = np.exp(parameter[K:-1])[leaf_test]
            lp, _, _, mean = mass_derivatives(
                *test, tau, np.r_[parameter[:K], parameter[-1]], family
            )
            predictions[name] = {
                "negative_mean_log_score": float(-lp.mean()),
                "predicted_claims_above_leaf_mean_bonus": float(mean[higher_bonus].sum()),
                "projected_claims_next_full_year_after_two": float(
                    projection_after_two(mean[two_claim_full_year], tau[two_claim_full_year], family).sum()
                ),
            }
        loss_flat = predictions["flat"]["negative_mean_log_score"]
        loss_slope = predictions["slope"]["negative_mean_log_score"]
        result["families"][family] = {
            "slope": float(slope[-1]),
            "frequency_ratio_per_ten_bonus_points": float(np.exp(slope[-1])),
            "relative_log_loss_reduction_percent": 100 * (loss_flat - loss_slope) / loss_flat,
            "flat": predictions["flat"], "slope_fit": predictions["slope"],
            "optimization_steps": [flat_steps, slope_steps],
            "scaled_gradient_residual": [flat_residual, slope_residual],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True,
                        help="Unpacked original pigbcart reproducibility archive root")
    parser.add_argument("--prepared-dir", type=Path,
                        help="Folder of data_mtpl_r1/r2/r3.npz; defaults to ARCHIVE/results")
    parser.add_argument("--data-csv", type=Path,
                        help="Public freMTPL2freq.csv; builds exact splits from archived row indices")
    parser.add_argument("--common-trees", type=Path, required=True,
                        help="V16 analyses/prior_sensitivity/common_trees.json")
    parser.add_argument("--posterior-leaves", type=Path, required=True,
                        help="V16 analyses/prior_sensitivity/posterior_leaves.csv")
    parser.add_argument("--splits", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()
    if not (args.archive / "code" / "run_data.py").is_file():
        parser.error("--archive must point to the unpacked original reproducibility archive")
    if args.data_csv and args.prepared_dir:
        parser.error("Use either --data-csv or --prepared-dir")
    prepared_dir = args.prepared_dir or args.archive / "results"
    trees = json.loads(args.common_trees.read_text())
    leaves = pd.read_csv(args.posterior_leaves)
    from_csv = (*load_public_csv(args.data_csv, args.archive), args.archive) if args.data_csv else None
    results = [run_split(split, prepared_dir, trees, leaves, from_csv)
               for split in args.splits]
    payload = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
