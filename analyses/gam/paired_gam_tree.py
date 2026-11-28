"""Replay reported test-policy log-score contrasts, using only the original
public archive's split indices and aggregate scores, and the new supplement.

Usage: python paired_gam_tree.py pigbcart-archive output.csv [--pointwise-dir DIR]
"""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np


def read_records(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pointwise-dir", type=Path,
                        help="Use fresh policy-level GAM scores from benchmark_gam.R.")
    supplementary = Path(__file__).resolve().parent
    parser.add_argument("--gam-scores", type=Path, default=supplementary / "gam_scores.csv")
    parser.add_argument("--score-pack", type=Path, default=supplementary / "gam_pig1_log_scores.npz")
    args = parser.parse_args()
    summaries = read_records(args.gam_scores)
    results = []
    with np.load(args.score_pack, allow_pickle=False) as pack:
        for summary in summaries:
            tag = summary["tag"]
            kind = summary["model"].removesuffix("-GAM")
            # All score vectors are in the row order of the public split file.
            with gzip.open(args.archive / "splits" / f"split_{tag}_test_rows.csv.gz", "rt") as handle:
                rows = [int(row["test_row"]) for row in csv.DictReader(handle)]
            row_text = "".join(f"{i}\n" for i in rows).encode("ascii")
            if hashlib.sha256(row_text).hexdigest() != pack[f"{tag}_row_sha256"].item():
                raise ValueError(f"{tag}: published test rows or their order differ")
            if len(rows) != int(summary["n_test"]):
                raise ValueError(f"{tag}: unexpected number of test policies")
            tree_log = pack[f"{tag}_pig1"]
            tree_summary = next(x for x in read_records(
                args.archive / "results" / f"results_data_v5_{tag}.csv") if x["model"] == "PIG1-conj")
            np.testing.assert_allclose(-tree_log.mean(), float(tree_summary["nll_pp"]),
                                       rtol=1e-12, atol=1e-14)
            if args.pointwise_dir:
                with gzip.open(args.pointwise_dir / f"{tag}_{kind}.csv.gz", "rt") as handle:
                    data = np.genfromtxt(handle, delimiter=",", names=True)
                np.testing.assert_array_equal(data["row"], rows)
                gam_log = data["log_prob"]
            else:
                gam_log = pack[f"{tag}_{kind}"]
            np.testing.assert_allclose(-gam_log.mean(), float(summary["nll"]),
                                       rtol=1e-12, atol=1e-14)
            if gam_log.shape != (len(rows),) or tree_log.shape != (len(rows),):
                raise ValueError(f"{tag}: unexpected score vector dimensions")
            gain = gam_log - tree_log
            results.append(dict(tag=tag, gam=summary["model"], tree="PIG1-conj",
                                gam_nll=-gam_log.mean(), tree_selected_nll=-tree_log.mean(),
                                gam_logscore_gain=gain.mean(),
                                conditional_se=gain.std(ddof=1)/np.sqrt(len(gain))))
    with args.output.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
