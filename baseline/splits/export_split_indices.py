"""Export the EXACT train/test row indices the reference used, for R to read.

    python3 export_split_indices.py <outdir>

Why this exists
---------------
The reference splits the prepared portfolio with

    rng  = numpy.random.default_rng(seed)
    perm = rng.permutation(n)
    n_te = int(round(0.10 * n))
    test, train = perm[:n_te], perm[n_te:]

R cannot reproduce NumPy's PCG64 stream, so `make_splits()` in R gives a
different partition at the same nominal seed. There is no need to reproduce the
generator: the partition is just a set of row indices, and they are exported
here once so that R can use the reference partition exactly.

The indices are positional into the prepared data frame -- the file after
capping, the exposure > 0 filter and, for the full-year tags, the exposure >=
0.999 filter -- in the order the CSV was read. Any preparation that yields the
same rows in the same order will therefore line up; `prepare_freMTPL2()` in R
preserves row order, and the row count is checked when the indices are loaded.

Only the TEST indices are stored: the training set is the complement, so
storing both would double the size for nothing.

This script needs no data file. It needs only the row count, which is a
published quantity: 677,991 prepared policies, of which 169,340 are full-year.
Pass --n / --n-fullyear to regenerate for a different release of the data.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os

import numpy as np

TEST_FRAC = 0.10
# replication r uses seed 100 + r, for the portfolio and the full-year subset alike
SEEDS = {"r1": 101, "r2": 102, "r3": 103}
FY_SEEDS = {"fy1": 101, "fy2": 102, "fy3": 103}


def split_indices(n: int, seed: int):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_te = int(round(TEST_FRAC * n))
    return np.sort(perm[:n_te]), n - n_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", nargs="?", default=".")
    ap.add_argument("--n", type=int, default=677991, help="prepared policies")
    ap.add_argument("--n-fullyear", type=int, default=169340)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    manifest = []
    for tags, n in ((SEEDS, args.n), (FY_SEEDS, args.n_fullyear)):
        for tag, seed in tags.items():
            te, n_tr = split_indices(n, seed)
            # 1-based on the way out, so R can use them directly
            out = (te + 1).astype(np.int64)
            path = os.path.join(args.outdir, f"split_{tag}_test_rows.csv.gz")
            with gzip.open(path, "wt") as fh:
                fh.write("test_row\n")
                fh.write("\n".join(map(str, out.tolist())))
                fh.write("\n")
            h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
            manifest.append(dict(tag=tag, seed=seed, n_rows=n, n_train=n_tr,
                                 n_test=len(te), file=os.path.basename(path),
                                 sha256_16=h))
            print(f"  {tag}: seed {seed}, {n} rows -> {n_tr} train, {len(te)} test")

    import csv
    with open(os.path.join(args.outdir, "split_manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    print(f"\nwrote {len(manifest)} index files and split_manifest.csv")
    print(f"numpy {np.__version__} (PCG64 is version-stable; these indices are "
          f"reproducible from this script alone)")


if __name__ == "__main__":
    main()
