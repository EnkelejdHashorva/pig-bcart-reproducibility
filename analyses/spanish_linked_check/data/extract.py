"""Write only the fields used to link and analyse annual motor liability records."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

FIELDS = """insured_id year policy_type policy_status business_type payment_frequency
bonus_score driver_age vehicle_age age_driving_licence fuel_type municipality_type
circulation_area liability_claims liability_exposure""".split()

def extract(source, target):
    temp = target.with_suffix(".partial")
    with ZipFile(source) as zipfile, zipfile.open("mmc2.csv") as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream, temp.open("w",newline="") as out:
        reader = csv.DictReader(stream, delimiter=";")
        missing=set(FIELDS)-set(reader.fieldnames)
        if missing: raise ValueError(sorted(missing))
        writer=csv.DictWriter(out,fieldnames=FIELDS,extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        for row in reader:
            writer.writerow(row)
    temp.replace(target)
    print("Source ZIP SHA-256", hashlib.sha256(source.read_bytes()).hexdigest())
    print("Panel extract SHA-256",hashlib.sha256(target.read_bytes()).hexdigest())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    args=p.parse_args()
    extract(args.source,args.target)
