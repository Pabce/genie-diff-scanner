#!/usr/bin/env python3
"""Compare a genie-diff-scan CSV with an xsec_scan (genie-xsec-scan) CSV of the same points.

    python validation/compare_scan_csv.py ours.csv scanner.csv [--json summary.json]

The scanner's component rows (GENIE interactions, e.g. QES:EM:hit=2212:...) are summed into the generators the
library reports (QEL-EM, MEC-EM, RES-EM, DIS-EM, ...) by their process prefix. Points are matched on batch
section and E'. For each component: the largest difference over the peak of that component in the section, and
the median and largest relative difference where the scanner value is above 5% of that peak.
"""
import argparse
import collections
import csv
import json

import numpy as np

PREFIX = {"QES": "QEL", "MEC": "MEC", "RES": "RES", "DIS": "DIS", "COH": "COH", "DFR": "DFR"}


def read(path):
    with open(path) as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith("#")))


def key(row):
    return row.get("batch", ""), round(float(row["E"]), 9), round(float(row["Eprime"] or "nan"), 9), round(float(row["costheta_l"] or "nan"), 9)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ours")
    p.add_argument("scanner")
    p.add_argument("--json")
    a = p.parse_args()
    ours = read(a.ours)
    scanner = collections.defaultdict(float)
    for row in read(a.scanner):
        if row["component"] == "total":
            name = "total"
        else:
            process, current = row["component"].split(":")[:2]
            name = f"{PREFIX[process]}-{current}"
        scanner[(key(row), name)] += float(row["value"])
    table = collections.defaultdict(list)
    for row in ours:
        if row["status"] == "ok":
            table[row["component"]].append((float(row["value"]), scanner[(key(row), row["component"])], row.get("batch", "")))
    result = {}
    for name, values in table.items():
        a_, b = np.array([v[0] for v in values]), np.array([v[1] for v in values])
        peaks = collections.defaultdict(float)
        for v in values:
            peaks[v[2]] = max(peaks[v[2]], abs(v[1]))
        peak = np.array([peaks[v[2]] for v in values])
        large = np.abs(b) > 0.05 * peak
        rel = np.abs(a_ - b) / np.where(large, np.abs(b), 1.0)
        result[name] = dict(points=len(a_), max_abs_diff_over_peak=float(np.max(np.abs(a_ - b) / np.maximum(peak, 1e-300))),
                            median_rel_above_5pct_of_peak=float(np.median(rel[large])) if large.any() else None,
                            max_rel_above_5pct_of_peak=float(np.max(rel[large])) if large.any() else None)
        print(f"{name:12s} {json.dumps(result[name])}")
    if a.json:
        with open(a.json, "w") as stream:
            json.dump(result, stream, indent=1)


if __name__ == "__main__":
    main()
