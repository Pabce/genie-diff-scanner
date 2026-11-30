"""Reduce a GENIE total-cross-section spline XML to a small per-channel JSON.

Check 4 of docs/VALIDATION.md compares this library's totals with GENIE's own
splines. The official files are hundreds of MB; this keeps only the requested
probes and targets and sums splines within a channel (over hit nucleon,
resonance and struck quark), keeping the per-nucleon split as well.

    python validation/extract_spline_reference.py SPLINES.xml[.gz] OUT.json \
        --probes 14 -14 --targets 1000060120 1000180400

Cross sections are left in GENIE natural units (GeV^-2), per target. Splines
for channels with a threshold start their knots at the threshold, so every
spline is interpolated in log(E) onto one common grid and set to zero below
its first knot.
"""
import argparse
import gzip
import json
import math
import re
from collections import defaultdict

import numpy as np

NAME = re.compile(r'<spline\s+name="([^"]+)"')
KNOT = re.compile(r"<E>\s*([-+.\deE]+)\s*</E>\s*<xsec>\s*([-+.\deE]+)\s*</xsec>")
FIELD = re.compile(r"(nu|tgt|N):(-?\d+)")
PROC = re.compile(r"proc:([^;]+)")


def parse_name(name):
    """Return (algorithm/config, probe, target, hit nucleon or None, channel)."""
    head, _, tail = name.partition("/nu:")
    fields = dict(FIELD.findall("nu:" + tail))
    proc = PROC.search(tail).group(1)
    charm = ";charm:" in tail
    channel = proc + (",charm" if charm else "")
    return head, int(fields["nu"]), int(fields["tgt"]), fields.get("N"), channel


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xml")
    ap.add_argument("out")
    ap.add_argument("--probes", type=int, nargs="+", default=[14, -14])
    ap.add_argument("--targets", type=int, nargs="+", required=True)
    ap.add_argument("--emin", type=float, default=0.1)
    ap.add_argument("--emax", type=float, default=100.0)
    ap.add_argument("--points", type=int, default=61)
    args = ap.parse_args()
    probes, targets = set(args.probes), set(args.targets)

    opener = gzip.open if args.xml.endswith(".gz") else open
    grid = np.logspace(math.log10(args.emin), math.log10(args.emax), args.points)
    total = {}      # (probe, target, alg, channel) -> array on grid
    by_hit = {}     # (probe, target, alg, channel, hit) -> array on grid
    tune = None
    key = None
    es, xs = [], []

    def flush():
        if key is None or not xs:
            return
        e, x = np.asarray(es), np.asarray(xs)
        lg, le = np.log(grid), np.log(e)
        on_grid = np.interp(np.minimum(lg, le[-1]), le, x, left=0.0)
        on_grid[lg > le[-1] + 1e-9] = np.nan      # beyond the last knot
        for store, k in ((total, key[:4]), (by_hit, key)):
            store[k] = on_grid if k not in store else store[k] + on_grid

    with opener(args.xml, "rt", encoding="latin-1") as fh:
        for line in fh:
            if "<knot>" in line:
                if key is not None:
                    m = KNOT.search(line)
                    es.append(float(m.group(1)))
                    xs.append(float(m.group(2)))
                continue
            m = NAME.search(line)
            if m:
                flush()
                alg, probe, target, hit, channel = parse_name(m.group(1))
                key = (probe, target, alg, channel, hit) if probe in probes and target in targets else None
                es, xs = [], []
            elif "<genie_tune" in line:
                tune = re.search(r'name="([^"]+)"', line).group(1)
        flush()

    energy = grid.tolist()
    total = {k: v.tolist() for k, v in total.items()}
    by_hit = {k: v.tolist() for k, v in by_hit.items()}
    out = {"tune": tune, "units": "GeV^-2 per target", "source": args.xml,
           "energy_GeV": energy, "channels": [], "by_hit": []}
    for (probe, target, alg, channel), v in sorted(total.items()):
        out["channels"].append(dict(probe=probe, target=target, algorithm=alg, channel=channel, xsec=v))
    for (probe, target, alg, channel, hit), v in sorted(by_hit.items(), key=lambda kv: tuple(map(str, kv[0]))):
        out["by_hit"].append(dict(probe=probe, target=target, algorithm=alg, channel=channel, hit=hit, xsec=v))
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print(f"{tune}: {len(out['channels'])} channel sums, {len(out['by_hit'])} per-hit sums, "
          f"{len(energy or [])} knots -> {args.out}")


if __name__ == "__main__":
    main()
