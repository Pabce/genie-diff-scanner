"""Check 4 on the standard matrix: every channel of a tune against GENIE's spline.

For one probe and one target, builds the whole tune, evaluates each channel at
exact knots of the reduced reference (validation/extract_spline_reference.py,
151 points from 0.1 to 100 GeV, which are knots of a 250-knot official spline)
and records the worst deviation. Results are merged into one summary file per
tune, so the matrix is filled one (probe, target) process at a time:

    scripts/memguard.py --limit-gb 6 -- .venv/bin/python validation/check4_matrix.py \
        --tune G18_10a_02_11a --reference out/official-splines/g18_10a/reduced.json \
        --probe 14 --target 1000080160 --out validation/g18_10a/matrix_summary.json

Deviation is relative where the reference is at least 1% of the channel's peak
over the energies used, and absolute in units of that peak below it (near
thresholds the absolute floor governs, docs/VALIDATION.md). A GENIE channel the
tune does not build, or a built channel GENIE has no spline for, is listed.

Nuclear QEL-CC through NewQELXSec, and the empirical MEC-CC scaled from it,
are averaged by GENIE over 500 thrown nucleons below
IntegralNuclearInfluenceCutoffEnergy, so a single spline scatters by 0.5 to 2%
there knot to knot, 5 to 10% just above threshold. For those the pass rule below
the cutoff is the cross-section-weighted mean deviation, sum(port)/sum(GENIE) - 1
(with the plain mean and rms reported), and no knot carrying at least 10% of
the channel's peak beyond 10%; above it, every knot. With a
momentum-dependent removal energy (LocalFGM with LFG-MomentumDependentErmv)
GENIE throws a nucleon momentum above the cutoff too, and the mean is taken
over every knot.
"""
import argparse
import json
import sys
import pathlib
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
from genie_diff_scanner.tunes import build_tune  # noqa: E402

PROCESS = {
    "QEL-CC": ("Weak[CC],QES",), "QEL-NC": ("Weak[NC],QES",),
    "MEC-CC": ("Weak[CC],MEC",), "MEC-NC": ("Weak[NC],MEC",),
    "RES-CC": ("Weak[CC],RES",), "RES-NC": ("Weak[NC],RES",),
    "DIS-CC": ("Weak[CC],DIS",), "DIS-NC": ("Weak[NC],DIS",), "DIS-CC-CHARM": ("Weak[CC],DIS,charm",),
    "COH-CC-PION": ("Weak[CC],COH",), "COH-NC-PION": ("Weak[NC],COH",),
    "QEL-CC-CHARM": ("Weak[CC],QES,charm",), "QEL-CC-LAMBDA": ("Weak[CC],QES",),
    "NUE-EL": ("Weak[NC],NuEEL", "Weak[CC+NC+interference],NuEEL"),
    "IMD": ("Weak[CC],IMD",), "IMD-ANH": ("Weak[CC],IMDAnh",),
    "DFR-CC": ("Weak[CC],DFR",), "DFR-NC": ("Weak[NC],DFR",),
    "QEL-EM": ("EM,QES",), "MEC-EM": ("EM,MEC",), "RES-EM": ("EM,RES",), "DIS-EM": ("EM,DIS",),
}
# 16 of the 151 knots, log-spaced from 0.1 to 100 GeV; 12.6 GeV instead of 10 GeV,
# where nuclear QE steps (IntegralNuclearInfluenceCutoffEnergy) and the knot sits on the step.
KNOTS = (0.1, 0.158, 0.251, 0.398, 0.631, 1.0, 1.585, 2.512, 3.981, 6.31, 12.589, 15.849, 25.119, 39.811, 63.096, 100.0)
FLOOR = 1e-2
TOLERANCE = 1e-2
KNOT_GUARD = 0.10     # single knot of a nucleon-averaged channel at or above GUARD_FLOOR of its peak
GUARD_FLOOR = 0.10
NOISY = {"QEL-CC": ("NievesQELCCPXSec", "LwlynSmithQELCCPXSec"), "MEC-CC": ("EmpiricalMECPXSec2015",)}
NUCLEON = (1000010010, 1000000010)


def noisy(generator, channel, target):
    return target not in NUCLEON and stem(channel.algorithm) in NOISY.get(generator, ())


def judge(row, energies, cutoff):
    """Pass or fail at TOLERANCE.

    A channel GENIE averages over thrown nucleons is judged by the
    cross-section-weighted mean deviation below the cutoff, sum(port) /
    sum(GENIE) - 1 over the knots there, within TOLERANCE, with no knot beyond
    KNOT_GUARD; above the cutoff every knot as usual. A plain mean of relative
    deviations is dominated by one or two knots just above threshold, where the
    cross section is small and GENIE's single-spline noise largest (5 to 10%).
    """
    if "worst" not in row:
        return row
    if not row.get("noisy"):
        row["state"] = "pass" if row["worst"] <= TOLERANCE else "fail"
        return row
    port, ref = np.asarray(row["port"]), np.asarray(row["reference"])
    peak = np.max(np.abs(ref))
    big = np.abs(ref) >= FLOOR * peak
    if row.get("noisy_everywhere"):
        # A momentum-dependent removal energy: above the cutoff GENIE still throws
        # one nucleon momentum per knot, so no knot is deterministic.
        cutoff = np.inf
    below, above = big & (energies <= cutoff), big & (energies > cutoff)
    rel = np.where(big, port / np.where(big, ref, 1.0) - 1, 0.0)
    row["mean_below_cutoff"] = float(rel[below].mean()) if below.any() else None
    row["rms_below_cutoff"] = float(rel[below].std()) if below.any() else None
    row["weighted_below_cutoff"] = float(port[below].sum() / ref[below].sum() - 1) if below.any() else None
    guarded = below & (np.abs(ref) >= GUARD_FLOOR * peak)
    row["worst_knot_below_cutoff"] = float(np.abs(rel[guarded]).max()) if guarded.any() else None
    row["worst_above_cutoff"] = float(np.abs(rel[above]).max()) if above.any() else None
    ok = ((row["weighted_below_cutoff"] is None or abs(row["weighted_below_cutoff"]) <= TOLERANCE) and
          (row["worst_knot_below_cutoff"] is None or row["worst_knot_below_cutoff"] <= KNOT_GUARD) and
          (row["worst_above_cutoff"] is None or row["worst_above_cutoff"] <= TOLERANCE))
    row["state"] = "pass" if ok else "fail"
    return row


def rejudge(path):
    """Re-apply judge() to every stored nucleon-averaged row of a summary."""
    doc = json.loads(pathlib.Path(path).read_text())
    for entry in doc["cases"].values():
        energies = np.asarray(entry.get("energies_GeV", doc["energies_GeV"]))
        for row in entry["channels"].values():
            if row.get("noisy"):
                judge(row, energies, 10.0)
    pathlib.Path(path).write_text(json.dumps(doc, indent=1))


def stem(algorithm):
    return algorithm.split("/")[0].replace("genie::", "")


def find(reference, generator, channel, probe, target):
    """The reference channel for one built channel: same process, same algorithm."""
    wanted = PROCESS[generator]
    hits = [c for c in reference["channels"]
            if c["probe"] == probe and c["target"] == target and c["channel"] in wanted]
    exact = [c for c in hits if c["algorithm"] == channel.algorithm]
    if exact:
        return exact
    return [c for c in hits if stem(c["algorithm"]) == stem(channel.algorithm)]


def deviation(port, ref):
    peak = float(np.max(np.abs(ref))) if len(ref) else 0.0
    if peak == 0.0:
        return {"worst": 0.0 if np.all(port == 0) else float("inf"), "relative_points": 0}
    big = np.abs(ref) >= FLOOR * peak
    rel = np.where(big, (port - ref) / np.where(big, ref, 1.0), 0.0)
    absolute = np.where(big, 0.0, (port - ref) / peak)
    worst_rel = float(np.max(np.abs(rel))) if big.any() else 0.0
    worst_abs = float(np.max(np.abs(absolute)))
    at = int(np.argmax(np.abs(rel))) if big.any() else int(np.argmax(np.abs(absolute)))
    return {"worst": max(worst_rel, worst_abs), "worst_relative": worst_rel, "worst_absolute_of_peak": worst_abs,
            "at_GeV": None, "_at": at, "relative_points": int(big.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--probe", type=int, required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="", help="one line on where the reference comes from")
    ap.add_argument("--generators", nargs="+", default=None, help="only these generators (default: the tune's list)")
    ap.add_argument("--rejudge", action="store_true", help="only re-apply the pass rule to --out")
    args = ap.parse_args() if "--rejudge" not in sys.argv else None
    if args is None:
        rejudge(sys.argv[sys.argv.index("--out") + 1])
        return

    reference = json.loads(pathlib.Path(args.reference).read_text())
    grid = np.asarray(reference["energy_GeV"])
    # The reference's knots nearest to KNOTS; with a sparse local spline some coincide.
    index = sorted({int(np.argmin(np.abs(np.log(grid / e)))) for e in KNOTS if grid[0] <= e * 1.2 and e <= grid[-1] * 1.2})
    energies = grid[index]

    t0 = time.time()
    model = build_tune(args.tune, args.probe, args.target, generators=args.generators, strict=False)
    rows, total_port, total_ref, used = {}, np.zeros(len(energies)), np.zeros(len(energies)), set()
    for generator, channel in model.channels.items():
        t1 = time.time()
        port = np.asarray(channel.sigma(dict(channel.parameters), energies))
        hits = find(reference, generator, channel, args.probe, args.target)
        row = {"algorithm": channel.algorithm, "seconds": round(time.time() - t1, 1)}
        if not hits:
            row["state"] = "no reference"
        else:
            ref = np.sum([np.asarray(c["xsec"])[index] for c in hits], axis=0)
            used.update(id(c) for c in hits)
            ref = np.nan_to_num(ref)
            d = deviation(port, ref)
            d["at_GeV"] = float(energies[d.pop("_at")])
            row.update(d, port=port.tolist(), reference=ref.tolist())
            if noisy(generator, channel, args.target):
                row["noisy"] = True
                nuclear = model.tune.algorithm(*model.tune.nuclear_model(args.target))
                if nuclear.get("LFG-MomentumDependentErmv", False):
                    row["noisy_everywhere"] = True
            cutoff = next((float(v) for k, v in channel.parameters.items()
                           if k.endswith("IntegralNuclearInfluenceCutoffEnergy")), 10.0)
            judge(row, energies, cutoff)
            total_port += port
            total_ref += ref
        rows[generator] = row
        jax.clear_caches()
    missing = sorted({f"{c['algorithm']} {c['channel']}" for c in reference["channels"]
                      if c["probe"] == args.probe and c["target"] == args.target and id(c) not in used
                      and np.any(np.asarray(c["xsec"])[index] > 0)})
    total = deviation(total_port, total_ref)
    total["at_GeV"] = float(energies[total.pop("_at")])
    total["state"] = "pass" if total["worst"] <= TOLERANCE else "fail"
    entry = {"energies_GeV": energies.tolist(), "reference": reference.get("source", args.reference),
             "channels": rows, "total": total, "absent": list(model.absent), "unsupported": model.unsupported,
             "genie_channels_not_built": missing, "seconds": round(time.time() - t0, 1)}

    out = pathlib.Path(args.out)
    doc = json.loads(out.read_text()) if out.is_file() else {}
    doc.setdefault("tune", args.tune)
    doc.setdefault("energies_GeV", energies.tolist())
    doc["reference"] = reference.get("source", args.reference)
    if args.note:
        doc["note"] = args.note
    case = f"{args.probe}|{args.target}"
    if args.generators:
        # Only some channels: no total, and merge into what other runs wrote for this case.
        entry["subset"] = True
        previous = doc.get("cases", {}).get(case)
        if previous is not None:
            previous["channels"].update(rows)
            previous["subset"] = True
            entry = previous
    doc.setdefault("cases", {})[case] = entry
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    failed = [g for g, r in rows.items() if r["state"] == "fail"]
    unreferenced = [g for g, r in rows.items() if r["state"] == "no reference"]
    print(f"{args.tune} probe {args.probe} target {args.target}: total {total['worst']:.2e} {total['state']}, "
          f"failed {failed}, no reference {unreferenced}, GENIE channels not built {missing}, {entry['seconds']} s")


if __name__ == "__main__":
    main()
