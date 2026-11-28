"""Extract two elapsed phases from the archived results for the reviewer response."""
import argparse
import csv
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("archive_results", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
with args.output.open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["split","model","search_minutes","two_prediction_chains_minutes","shape_mh_accept"])
    for split in ("r1", "r2", "r3", "fy1", "fy2", "fy3"):
        with (args.archive_results / f"results_data_v5_{split}.csv").open() as src:
            fits = {row["model"]: row for row in csv.DictReader(src)}
        for name in ("PIG1-conj", "NB1-leaf"):
            row = fits[name]
            writer.writerow([split, name, float(row["secs_search"])/60,
                             float(row["secs_chain"])/60, float(row["shape_mh_accept"])])
