"""Fingerprint the data release and row ORDER the exported split indices assume.

    python3 make_fingerprints.py <freMTPL2freq.csv> <splits_dir>

Why this exists
---------------
`export_split_indices.py` writes POSITIONAL row indices. Positional indices are
only meaningful against a particular prepared frame: the same policies in a
different order, or a different release with the same row count, would both
accept the indices silently and then select a different set of policies.

A row-count check cannot detect either. So this script records, for each split
tag, quantities that a reordering or a release change must move:

  prepared_idpol_checksum  order-sensitive hash of the whole IDpol sequence
  test_idpol_checksum      the same hash of the IDpol values AT the test indices
  first_test_idpol,
  last_test_idpol          the first and last selected policy identifiers
  test_claims              total claims over the test rows
  test_exposure            total exposure over the test rows
  prepared_idpol_sha256,
  test_idpol_sha256        SHA-256 of the same two sequences, for a reader who
                           has a SHA-256 available and wants a cryptographic one

The two `*_checksum` columns are what `verify_reference_data()` in R checks,
because base R has no cryptographic hash and requiring `digest` or `openssl`
merely to confirm a data file would be a poor trade. The two `*_sha256` columns
are recorded alongside them so nothing is lost. See `seq_checksum.py` for the
checksum's definition and its limits.

The preparation below mirrors `prepare_freMTPL2()` exactly, including the order
of operations: the caps are applied BEFORE the zero-exposure filter, and the
full-year subset is selected on the CAPPED exposure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seq_checksum import seq_checksum  # noqa: E402

SEEDS = {"r1": 101, "r2": 102, "r3": 103}
FY_SEEDS = {"fy1": 101, "fy2": 102, "fy3": 103}


def prepare(path: str, fullyear: bool) -> pd.DataFrame:
    """The R `prepare_freMTPL2()` conventions, in the same order."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["ClaimNb"] = pd.to_numeric(df["ClaimNb"], errors="coerce").fillna(0)
    df["Exposure"] = pd.to_numeric(df["Exposure"], errors="coerce")
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["Exposure"] = df["Exposure"].clip(upper=1)
    df = df[df["Exposure"].notna() & (df["Exposure"] > 0)]
    if fullyear:
        df = df[df["Exposure"] >= 0.999]
    return df.reset_index(drop=True)


def sha(seq) -> str:
    h = hashlib.sha256()
    for item in seq:
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("splits_dir", nargs="?", default=".")
    args = ap.parse_args()

    man = {r["tag"]: r for r in csv.DictReader(
        open(os.path.join(args.splits_dir, "split_manifest.csv")))}

    rows = []
    for tags, fullyear, label in ((SEEDS, False, "all"), (FY_SEEDS, True, "fullyear")):
        df = prepare(args.csv_path, fullyear)
        if "IDpol" not in df.columns:
            raise SystemExit("the CSV export has no IDpol column; row identity "
                             "cannot be fingerprinted without it")
        ids = df["IDpol"].astype("int64").astype(str).tolist()
        prep_ck, prep_sha = seq_checksum(ids), sha(ids)
        for tag, seed in tags.items():
            m = man[tag]
            if int(m["n_rows"]) != len(df):
                raise SystemExit(
                    f"{tag}: the manifest was built for {m['n_rows']} rows but "
                    f"this release prepares to {len(df)}. Re-run "
                    f"export_split_indices.py with --n / --n-fullyear set to the "
                    f"row counts of THIS release before fingerprinting it.")
            te = pd.read_csv(os.path.join(args.splits_dir, m["file"]))["test_row"]
            te0 = te.to_numpy() - 1                      # the files are 1-based
            tid = [ids[i] for i in te0]
            sub = df.iloc[te0]
            rows.append(dict(
                tag=tag, seed=seed, subset=label, n_rows=len(df), n_test=len(te0),
                n_train=len(df) - len(te0),
                prepared_idpol_checksum=prep_ck,
                test_idpol_checksum=seq_checksum(tid),
                first_test_idpol=tid[0], last_test_idpol=tid[-1],
                test_claims=int(sub["ClaimNb"].sum()),
                test_exposure=f"{sub['Exposure'].sum():.6f}",
                prepared_idpol_sha256=prep_sha, test_idpol_sha256=sha(tid)))
            print(f"  {tag}: {len(df)} prepared, {len(te0)} test, "
                  f"{rows[-1]['test_claims']} claims, "
                  f"IDpol {tid[0]}..{tid[-1]}")

    out = os.path.join(args.splits_dir, "split_fingerprints.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
    print("pandas", pd.__version__)


if __name__ == "__main__":
    main()
