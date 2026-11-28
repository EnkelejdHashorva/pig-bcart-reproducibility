"""Bin-free decomposition of the dispersion moment denominator in freMTPL2freq.

Usage: python3 duration_decomposition.py freMTPL2freq.csv > duration_decomposition.csv
The calculation uses only the Python standard library.
"""
import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Totals:
    n: int = 0
    claims: int = 0
    exposure: float = 0
    exposure_sq: float = 0
    rates: float = 0
    pairs: float = 0
    counts_sq_over_exposure: float = 0

    def add(self, count, exposure):
        self.n += 1
        self.claims += count
        self.exposure += exposure
        self.exposure_sq += exposure ** 2
        self.rates += count / exposure
        self.pairs += count * (count - 1) / exposure
        self.counts_sq_over_exposure += count ** 2 / exposure

    def result(self, name):
        n = self.n
        if n < 2:
            raise ValueError(f"at least two observations needed for {name}")
        rate = self.claims / self.exposure
        mean_exposure = self.exposure / n
        duration_term = (self.rates - n * rate) / (n - 1)
        pairs_term = (self.pairs - rate ** 2 * self.exposure) / (n - 1)
        correction = rate / (n - 1)
        denominator = (self.counts_sq_over_exposure - self.claims * rate) / (n - 1) - rate
        if not math.isclose(denominator, duration_term + pairs_term + correction,
                            abs_tol=1e-10, rel_tol=1e-10):
            raise ArithmeticError("the decomposition disagrees with the original denominator")
        cv = (self.exposure - self.exposure_sq / self.exposure) / (n - 1)
        return dict(sample=name, policies=n, claims=self.claims,
                    mean_exposure=mean_exposure, frequency=rate,
                    duration_term=duration_term, pair_count_term=pairs_term,
                    finite_sample_correction=correction, denominator=denominator,
                    duration_share=duration_term/denominator if denominator else "",
                    frozen_shape=rate ** 2 * cv/denominator if denominator > 0 else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    full, whole = Totals(), Totals()
    with args.input.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            raw_count = float(row["ClaimNb"] or 0)
            raw_exposure = float(row["Exposure"])
            if not math.isfinite(raw_count) or raw_count < 0 or not raw_count.is_integer():
                raise ValueError(f"invalid ClaimNb: {raw_count}")
            if not math.isfinite(raw_exposure) or raw_exposure <= 0:
                continue
            count = min(int(raw_count), 4)
            exposure = min(raw_exposure, 1.)
            whole.add(count, exposure)
            if exposure >= .999:  # same threshold as the published preparation
                full.add(count, exposure)
    rows = [whole.result("all"), full.result("full_year")]
    output = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    output.writeheader()
    output.writerows(rows)


if __name__ == "__main__":
    main()
