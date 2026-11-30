"""Assemble the G18_10a_02_11a census: port totals against the official spline.

Reads the per-group result.json files written by the census scripts under
out/tune-census/g18_10a/ and the reduced spline, re-derives every ratio with
log-log interpolation, and writes validation/g18_10a/census_summary.json.
"""
import collections
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CENSUS = ROOT / "out/tune-census/g18_10a"
CHANNELS = {  # census label -> (spline algorithm stem, spline channel)
    "QEL-CC": ("NievesQELCC", "Weak[CC],QES"), "QEL-NC": ("AhrensNCEL", "Weak[NC],QES"),
    "MEC-CC": ("NievesSimoVacasMEC", "Weak[CC],MEC"), "MEC-NC": ("EmpiricalMEC", "Weak[NC],MEC"),
    "RES-CC": ("BergerSehgalRES", "Weak[CC],RES"), "RES-NC": ("BergerSehgalRES", "Weak[NC],RES"),
    "DIS-CC-CHARM": ("AivazisCharm", "Weak[CC],DIS,charm"),
    "DIS-CC": ("KNOTunedQPMDIS", "Weak[CC],DIS"), "DIS-NC": ("KNOTunedQPMDIS", "Weak[NC],DIS"),
    "COH-CC": ("BergerSehgalCOHPi", "Weak[CC],COH"), "COH-NC": ("BergerSehgalCOHPi", "Weak[NC],COH"),
    "QEL-CC-CHARM": ("KovalenkoQELCharm", "Weak[CC],QES,charm"), "QEL-CC-LAMBDA": ("PaisQELLambda", "Weak[CC],QES"),
    "NUE-EL": ("NuElectron", "Weak[NC],NuEEL"), "IMD": ("BardinIMDRadCor", "Weak[CC],IMD"),
    "DFR-CC": ("ReinDFR", "Weak[CC],DFR"), "DFR-NC": ("ReinDFR", "Weak[NC],DFR"),
}


def label(raw):
    raw = raw.upper().replace("_", "-")
    for name in sorted(CHANNELS, key=len, reverse=True):
        if raw.startswith(name):
            return name
    return None


def main():
    spline = {}
    for name in ("spline_nuclei.json", "spline_free.json"):
        doc = json.loads((CENSUS / name).read_text())
        grid = np.asarray(doc["energy_GeV"])
        for c in doc["channels"]:
            spline[(c["algorithm"], c["channel"], c["probe"], c["target"])] = np.asarray(c["xsec"])

    def reference(channel, probe, target, energy):
        stem, chan = CHANNELS[channel]
        hits = [v for (alg, ch, p, t), v in spline.items()
                if stem in alg and ch == chan and p == probe and t == target]
        if not hits:
            return None
        x = hits[0]
        if np.interp(np.log(energy), np.log(grid), x) <= 0:
            return 0.0
        return float(np.exp(np.interp(np.log(energy), np.log(grid), np.log(np.maximum(x, 1e-300)))))

    port = {}
    for group in ("qe", "mec", "res", "dis", "small"):
        for r in json.loads((CENSUS / group / "result.json").read_text()):
            name = label(r["channel"])
            if name is None or r.get("port_xsec") is None:
                continue
            key = (name, int(r["probe"]), int(r["target"]), round(float(r["energy_GeV"]), 6))
            port.setdefault(key, float(r["port_xsec"]))   # first row wins (production settings listed first)

    worst = collections.defaultdict(lambda: (0.0, None))
    for (name, probe, target, energy), value in port.items():
        ref = reference(name, probe, target, energy)
        if not ref:
            continue
        dev = value / ref - 1
        if abs(dev) >= abs(worst[(name, probe)][0]):
            worst[(name, probe)] = (dev, dict(target=target, energy_GeV=energy))

    totals = []
    for probe in (14, -14):
        for target in (1000060120,):
            for energy in (1.0, 2.0, 5.0, 10.0):
                p_sum = s_sum = 0.0
                missing = []
                for (alg, chan, p, t), x in spline.items():
                    if p != probe or t != target:
                        continue
                    name = next(n for n, (stem, c) in CHANNELS.items() if stem in alg and c == chan)
                    ref = reference(name, probe, target, energy)
                    if not ref:
                        continue
                    s_sum += ref
                    key = (name, probe, target, energy)
                    if key in port:
                        p_sum += port[key]
                    else:
                        missing.append(name)
                covered = sum(reference(n, probe, target, energy) or 0 for n in CHANNELS
                              if (n, probe, target, energy) in port)
                totals.append(dict(probe=probe, target=target, energy_GeV=energy, port_sum=p_sum,
                                   spline_sum_of_computed=covered, spline_total=s_sum,
                                   ratio_on_computed=p_sum / covered if covered else None,
                                   spline_fraction_computed=covered / s_sum, not_computed=missing))

    out = dict(tune="G18_10a_02_11a", units="GeV^-2 per target",
               worst_deviation={f"{n}|{p}": dict(deviation=d, at=at) for (n, p), (d, at) in sorted(worst.items())},
               carbon_totals=totals, points=len(port))
    (ROOT / "validation/g18_10a/census_summary.json").write_text(json.dumps(out, indent=1))
    print(f"{len(port)} port points")
    print("worst |port/spline - 1| per channel and probe:")
    for (n, p), (d, at) in sorted(worst.items()):
        print(f"  {n:14s} {p:4d}  {d:+.2e}  at E={at['energy_GeV']} target={at['target']}")
    print("carbon totals (sum over channels computed at that energy):")
    for t in totals:
        print(f"  probe {t['probe']:4d} E={t['energy_GeV']:5.1f}  port/spline={t['ratio_on_computed']:.5f}  "
              f"covers {100 * t['spline_fraction_computed']:.2f}% of spline total  missing={t['not_computed']}")


if __name__ == "__main__":
    main()
