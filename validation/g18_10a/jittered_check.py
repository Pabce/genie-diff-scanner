"""Native check of parameter wiring for G18_10a_02_11a.

Every fit parameter is moved by a seeded random amount of up to 5%, GENIE's own
splines are regenerated at those values, and this library's totals at the same
values are compared with them, channel by channel. A parameter that the port
ignores, mis-scales or routes to the wrong consumer shows up as a mismatch.

    python validation/g18_10a/jittered_check.py native    # gmkspl at the perturbed values
    python validation/g18_10a/jittered_check.py nominal   # gmkspl at the tune's values, same knots
    python validation/g18_10a/jittered_check.py compare   # needs genie_diff_scanner.tunes channel modules

What is compared is the response to the perturbation, sigma(perturbed) /
sigma(nominal), from GENIE and from this library. Both native splines have the
same 30 knots, so the interpolation error of a sparse spline cancels in GENIE's
ratio; comparing absolute values against a 30-knot spline is wrong by several
percent where a channel turns on. Absolute agreement at nominal values is
checked separately against the official 250-knot spline.

The native stages are independent of this library. Outputs go to
out/native/g18_10a/, and compare writes validation/g18_10a/jittered_summary.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "validation"))
sys.path.insert(0, str(REPO / "src"))
from native_spline import native_spline  # noqa: E402
from genie_diff_scanner.tunes.resolve import resolve_tune  # noqa: E402

TUNE = "G18_10a_02_11a"
TARGET = 1000060120
# CommonParam.xml keys a fit would vary. Fundamental constants are left alone.
KEYS = (
    "QEL-Ma", "QEL-FA0", "QEL-Mv", "AnomMagnMoment-P", "AnomMagnMoment-N",
    "RES-Ma", "RES-CC-XSecScale", "DIS-CC-XSecScale", "Wcut",
    "DIS-HMultWgt-vp-CC-m2", "DIS-HMultWgt-vp-CC-m3", "DIS-HMultWgt-vn-CC-m2", "DIS-HMultWgt-vn-CC-m3",
    "DIS-HMultWgt-vp-NC-m2", "DIS-HMultWgt-vp-NC-m3", "DIS-HMultWgt-vn-NC-m2", "DIS-HMultWgt-vn-NC-m3",
    "CKM-Vud", "CKM-Vus", "CKM-Vcd", "CKM-Vcs", "WeinbergAngle", "Charm-Mass",
    "RFG-NucRemovalE@Pdg=1000060120", "NUCL-R0", "COH-Ro", "SU3-D", "SU3-F",
)
# (probe, generator list, emax): one gmkspl process each
RUNS = (
    (14, "CCQE", 20.0), (14, "NCEL", 20.0), (14, "CCMEC", 20.0), (14, "NCMEC", 20.0),
    (14, "RES", 20.0), (14, "DIS", 20.0), (14, "COHPION", 20.0), (14, "Charm", 20.0),
    (-14, "CCQE", 20.0), (-14, "RES", 20.0), (-14, "LambdaCCQE", 20.0),
)
GENERATOR_OF = {  # spline (algorithm stem, channel) -> generator name
    ("NievesQELCC", "Weak[CC],QES"): "QEL-CC", ("AhrensNCEL", "Weak[NC],QES"): "QEL-NC",
    ("NievesSimoVacasMEC", "Weak[CC],MEC"): "MEC-CC", ("EmpiricalMEC", "Weak[NC],MEC"): "MEC-NC",
    ("BergerSehgalRES", "Weak[CC],RES"): "RES-CC", ("BergerSehgalRES", "Weak[NC],RES"): "RES-NC",
    ("KNOTunedQPMDIS", "Weak[CC],DIS"): "DIS-CC", ("KNOTunedQPMDIS", "Weak[NC],DIS"): "DIS-NC",
    ("BergerSehgalCOHPi", "Weak[CC],COH"): "COH-CC-PION", ("BergerSehgalCOHPi", "Weak[NC],COH"): "COH-NC-PION",
    ("AivazisCharm", "Weak[CC],DIS,charm"): "DIS-CC-CHARM", ("KovalenkoQELCharm", "Weak[CC],QES,charm"): "QEL-CC-CHARM",
    ("PaisQELLambda", "Weak[CC],QES"): "QEL-CC-LAMBDA",
}
ENERGIES = (0.7, 1.0, 2.0, 5.0, 8.0, 15.0)


def jitter(seed, amplitude=0.05):
    tune = resolve_tune(TUNE)
    common = {}
    for values in tune.sets("CommonParam.xml").values():
        common.update({k: v for k, v in values.items() if isinstance(v, float)})
    rng = np.random.default_rng(seed)
    return {key: float(common[key] * (1 + amplitude * rng.uniform(-1, 1))) for key in KEYS}


def directory(seed):
    return REPO / (f"out/native/g18_10a/jitter-{seed}" if seed is not None else "out/native/g18_10a/nominal")


def run_native(seed, workers):
    values = jitter(seed) if seed is not None else None
    base = directory(seed)
    base.mkdir(parents=True, exist_ok=True)
    if values:
        (base / "jitter.json").write_text(json.dumps(values, indent=1))
    started = time.time()

    def one(run):
        probe, name, emax = run
        out = base / f"{name}_{probe}"
        native_spline(TUNE, probe, TARGET, name, out, overrides=values, emax=emax)
        return run

    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, run): run for run in RUNS}
        for done in as_completed(futures):
            run = futures[done]
            try:
                done.result()
                state = "done"
            except Exception as error:  # keep going; report at the end
                state = f"FAILED {type(error).__name__}: {error}"
            print(f"[{time.time() - started:6.0f} s] {run[1]:10s} probe {run[0]:4d}: {state}", flush=True)


def _native(base, probe):
    """{generator: (grid, xsec)} from the reduced references of one probe."""
    found = {}
    for run_probe, name, _ in RUNS:
        reference = base / f"{name}_{probe}" / "reference.json"
        if run_probe != probe or not reference.is_file():
            continue
        doc = json.loads(reference.read_text())
        for c in doc["channels"]:
            generator = next((g for (stem, chan), g in GENERATOR_OF.items()
                              if stem in c["algorithm"] and chan == c["channel"]), None)
            if generator:
                found[generator] = (np.asarray(doc["energy_GeV"]), np.asarray(c["xsec"]))
    return found


def _at(grid, x, energy):
    if not np.interp(np.log(energy), np.log(grid), x) > 0:
        return 0.0
    return float(np.exp(np.interp(np.log(energy), np.log(grid), np.log(np.maximum(x, 1e-300)))))


def run_compare(seed, tolerance):
    import jax
    jax.config.update("jax_enable_x64", True)
    from genie_diff_scanner.tunes import build_tune

    values = json.loads((directory(seed) / "jitter.json").read_text())
    rows, summary = [], {}
    for probe in (14, -14):
        model = build_tune(TUNE, probe, TARGET, strict=False)
        ignored = sorted(set(values) - set(model.parameters))
        moved = {k: v for k, v in values.items() if k in model.parameters}
        port_moved = {name: np.asarray(v) for name, v in model.components(moved, ENERGIES).items()}
        port_nominal = {name: np.asarray(v) for name, v in model.components({}, ENERGIES).items()}
        native_moved, native_nominal = _native(directory(seed), probe), _native(directory(None), probe)
        for generator in sorted(set(native_moved) & set(native_nominal) & set(port_moved)):
            for i, energy in enumerate(ENERGIES):
                a, b = _at(*native_moved[generator], energy), _at(*native_nominal[generator], energy)
                if not (a > 0 and b > 0 and port_nominal[generator][i] > 0):
                    continue
                native_response = a / b
                port_response = float(port_moved[generator][i] / port_nominal[generator][i])
                rows.append(dict(generator=generator, probe=probe, energy_GeV=energy,
                                 native_response=native_response, port_response=port_response,
                                 ratio=port_response / native_response))
                key = f"{generator}|{probe}"
                summary[key] = max(summary.get(key, 0.0), abs(port_response / native_response - 1))
        summary[f"ignored_by_port|{probe}"] = ignored
    out = dict(tune=TUNE, target=TARGET, seed=seed, jitter=values, tolerance=tolerance,
               compared="sigma(perturbed)/sigma(nominal), port over native", worst_deviation=summary, rows=rows)
    (REPO / "validation/g18_10a/jittered_summary.json").write_text(json.dumps(out, indent=1))
    by = {}
    for row in rows:
        by.setdefault((row["generator"], row["probe"]), []).append(row)
    for (generator, probe), items in sorted(by.items()):
        worst = summary[f"{generator}|{probe}"]
        size = max(abs(r["native_response"] - 1) for r in items)
        print(f"{generator:14s} {probe:4d}  response up to {100 * size:5.1f}%   worst port/native of the response "
              f"{worst:.2e}  {'pass' if worst <= tolerance else 'FAIL'}")
    for key, value in summary.items():
        if key.startswith("ignored"):
            print(f"{key}: {value}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("native", "nominal", "compare"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tolerance", type=float, default=0.01)
    args = ap.parse_args()
    if args.stage == "native":
        run_native(args.seed, args.workers)
    elif args.stage == "nominal":
        run_native(None, args.workers)
    else:
        run_compare(args.seed, args.tolerance)
