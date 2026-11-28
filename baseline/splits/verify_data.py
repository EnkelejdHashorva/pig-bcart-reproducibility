"""Check a copy of freMTPL2freq against the reference fingerprints. Read-only.

    MTPL_CSV=/path/to/freMTPL2freq.csv python3 splits/verify_data.py [tag ...]

Run from the archive root. With no tag argument it checks all six:
r1, r2, r3, fy1, fy2, fy3. Exit status 0 if every check passes, 1 otherwise.

WHY THIS EXISTS, AND WHY IT IS NOT make_fingerprints.py
-------------------------------------------------------
`make_fingerprints.py` WRITES split_fingerprints.csv. Running it against a
different release would silently replace the reference values with that
release's values, and the discrepancy it was meant to reveal would disappear.
This script only READS split_fingerprints.csv and compares. It never writes.

WHAT IS CHECKED, AND WHY A ROW COUNT IS NOT ENOUGH
--------------------------------------------------
The shipped split files hold POSITIONAL row indices. A frame with the same
policies in a different order has the same row count, passes a count check, and
then selects a different set of policies with no error at all. So this compares,
per tag:

  * the prepared row count;
  * an order-sensitive checksum of the whole prepared IDpol sequence;
  * the same checksum of the IDpol values AT the test indices;
  * the first and last selected IDpol;
  * the claim total and the exposure total over the test rows.

Each of the last five moves under any permutation of the input, under any change
of release, and under any change to the filtering.

The preparation is not reimplemented here: `prepare_data.load()` from the code
directory is used, so this checks the same frame the analysis builds.
"""
from __future__ import annotations

import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)                      # seq_checksum
sys.path.insert(0, os.path.join(ROOT, "code"))  # prepare_data

from seq_checksum import seq_checksum  # noqa: E402

TAGS = ["r1", "r2", "r3", "fy1", "fy2", "fy3"]
SUBSET_OF = {"r1": "all", "r2": "all", "r3": "all",
             "fy1": "fullyear", "fy2": "fullyear", "fy3": "fullyear"}


def id_chr(series):
    """Render IDpol exactly as make_fingerprints.py did.

    The public CSV export writes one identifier in scientific notation
    (IDpol as 1e+05), so the column is typed float. The integer rendering is the
    canonical one; a text rendering would spell that single row differently and
    the checksum would not match.
    """
    return series.astype("int64").astype(str).tolist()


def main() -> int:
    import pandas as pd
    import prepare_data

    tags = sys.argv[1:] or TAGS
    fp = {r["tag"]: r for r in csv.DictReader(
        open(os.path.join(HERE, "split_fingerprints.csv")))}
    man = {r["tag"]: r for r in csv.DictReader(
        open(os.path.join(HERE, "split_manifest.csv")))}

    ok_all = True
    prepared = {}
    for tag in tags:
        if tag not in fp:
            print(f"{tag}: no reference fingerprint"); ok_all = False; continue
        subset = SUBSET_OF[tag]
        if subset not in prepared:
            prepare_data.SUBSET = subset
            prepared[subset] = prepare_data.load()
        df = prepared[subset]
        want = fp[tag]

        rows = [("prepared row count", want["n_rows"], str(len(df)))]
        if "IDpol" not in df.columns:
            rows.append(("IDpol present (identity checkable)", "yes", "no"))
        elif len(df) == int(want["n_rows"]):
            ids = id_chr(df["IDpol"])
            te = pd.read_csv(os.path.join(HERE, man[tag]["file"]))["test_row"].to_numpy() - 1
            tid = [ids[i] for i in te]
            sub = df.iloc[te]
            rows += [
                ("prepared IDpol sequence checksum", want["prepared_idpol_checksum"],
                 seq_checksum(ids)),
                ("test-row IDpol checksum", want["test_idpol_checksum"], seq_checksum(tid)),
                ("first test IDpol", want["first_test_idpol"], tid[0]),
                ("last test IDpol", want["last_test_idpol"], tid[-1]),
                ("test-row claim total", want["test_claims"], str(int(sub["ClaimNb"].sum()))),
                ("test-row exposure total", want["test_exposure"],
                 f"{sub['Exposure'].sum():.6f}"),
            ]

        print(f"\n== {tag} ({subset}) ==")
        for name, exp, got in rows:
            good = str(exp) == str(got)
            ok_all &= good
            print(f"  {name:36s} {'OK  ' if good else 'FAIL'}  "
                  f"expected {exp}" + ("" if good else f", observed {got}"))

    print()
    if ok_all:
        print("data verified: release, row identity and row order match the reference")
    else:
        print("MISMATCH. The shipped split indices are positional, so a different\n"
              "release, different filtering or a REORDERED frame would each produce a\n"
              "different partition. Do not use the indices with this copy of the data.\n"
              "See DATA.md for the expected source and SHA256 of the analysed CSV.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
