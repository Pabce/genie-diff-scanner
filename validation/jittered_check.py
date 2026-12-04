"""Check 1 in integrated form for any tune: GENIE's response to moved parameters
against this library's (docs/VALIDATION.md).

Every continuous parameter of the selected channels that GENIE reads from XML
is moved by a seeded random amount of up to 5%. GENIE's splines are made at the
moved and at the nominal values with the same knots, and the response
sigma(moved) / sigma(nominal) is compared with this library's at the same
values. A parameter the port ignores, mis-scales or routes to the wrong
consumer shows up as a mismatch.

    python validation/jittered_check.py SPEC native     # gmkspl, moved and nominal, two at a time
    python validation/jittered_check.py SPEC compare    # writes validation/<tune dir>/jittered_<SPEC>.json

Run compare through scripts/memguard.py. Native outputs go to out/native/<SPEC>/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "validation"))
sys.path.insert(0, str(REPO / "src"))
from native_spline import native_spline  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT, resolve_tune  # noqa: E402

C12, PROTON = 1000060120, 1000010010
SUSAV2_MEC = REPO / "out/tune-census/g24_20i/override/SuSAv2MECHadronTensorModel.xml"   # subnormal tensor entry set to 0
QE_CAP_9600 = REPO / "out/tune-census/g24_20i/override_qe9600/NewQELXSec.xml"         # AR23 QE does not converge uncapped
WEAK = (0.7, 1.0, 2.0, 5.0, 8.0, 15.0)
EM = (0.7, 1.0, 2.0, 4.0, 6.0, 9.0)

# name: tune, generators compared, and gmkspl runs (probe, target, generator list, energies, emax, extra XML files)
SPECS = {
    "g18_10a_rest": dict(tune="G18_10a_02_11a", generators=("MEC-CC", "QEL-CC-CHARM", "NUE-EL", "IMD", "DFR-CC", "DFR-NC"),
                         # read by KovalenkoQELCharmPXSec::LoadConfig with GetParamDef; absent from every XML file
                         insert={k: ("KovalenkoQELCharmPXSec.xml", "Default") for k in
                                 ("Scale-LambdaP", "Scale-SigmaP", "Scale-SigmaPP", "Res-DeltaM-Lambda", "Res-DeltaM-Sigma", "Mo")},
                         runs=((14, C12, "CCMEC", WEAK, 20.0, ()), (14, C12, "CharmCCQE", (5.0, 8.0, 15.0), 20.0, ()),
                               (14, C12, "NuEElastic", WEAK, 20.0, ()), (-14, C12, "NuEElastic", WEAK, 20.0, ()),
                               (14, C12, "IMD", (12.0, 15.0, 19.0), 20.0, ()), (14, PROTON, "DFR", (2.0, 5.0, 8.0, 15.0), 20.0, ()))),
    "g18_10i": dict(tune="G18_10i_00_000", generators=("QEL-CC",),
                    runs=((14, C12, "CCQE", WEAK, 20.0, ()), (-14, C12, "CCQE", WEAK, 20.0, ()))),
    "g18_02a": dict(tune="G18_02a_00_000", generators=("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC"),
                    runs=((14, C12, "CCQE", WEAK, 20.0, ()), (-14, C12, "CCQE", WEAK, 20.0, ()),
                          (14, C12, "NCEL", WEAK, 20.0, ()), (14, C12, "CCMEC", WEAK, 20.0, ()), (14, C12, "NCMEC", WEAK, 20.0, ()))),
    "g18_01a": dict(tune="G18_01a_00_000", generators=("RES-CC", "RES-NC", "COH-CC-PION", "COH-NC-PION"),
                    # ReinSehgalRESPXSec::LoadConfig reads these with GetParamDef (6, 4, 2); no XML file of this tune sets them
                    insert={k: ("ReinSehgalRESPXSec.xml", "Default") for k in
                            ("MaxNWidthForN0Res", "MaxNWidthForGNRes", "MaxNWidthForN2Res")},
                    runs=((14, PROTON, "RES", WEAK, 20.0, ()), (-14, PROTON, "RES", WEAK, 20.0, ()),
                          (14, C12, "COHPION", WEAK, 20.0, ()), (-14, C12, "COHPION", WEAK, 20.0, ()))),
    "g21_11a": dict(tune="G21_11a_00_000", generators=("QEL-CC", "MEC-CC"),
                    runs=((14, C12, "CCQE", WEAK, 20.0, ()), (-14, C12, "CCQE", WEAK, 20.0, ()),
                          (14, C12, "CCMEC", WEAK, 20.0, (SUSAV2_MEC,)), (-14, C12, "CCMEC", WEAK, 20.0, (SUSAV2_MEC,)))),
    "g24_20i": dict(tune="G24_20i_00_000", generators=("QEL-CC", "MEC-CC"),
                    runs=((14, C12, "CCQE", WEAK, 20.0, (QE_CAP_9600,)),
                          (14, C12, "CCMEC", WEAK, 20.0, (SUSAV2_MEC,)), (-14, C12, "CCMEC", WEAK, 20.0, (SUSAV2_MEC,)))),
    "gem21_11a": dict(tune="GEM21_11a_00_000", generators=("QEL-EM", "MEC-EM", "RES-EM", "DIS-EM"),
                      # BSKLNBaseRESPXSec2014::LoadConfig reads these with GetParamDef
                      insert={k: ("BergerSehgalRESPXSec2014.xml", "Default") for k in
                              ("MaxNWidthForN0Res", "MaxNWidthForGNRes", "MaxNWidthForN2Res")},
                      runs=((11, C12, "EMQE", EM, 10.0, ()), (11, C12, "EMMEC", EM, 10.0, ()),
                            (11, PROTON, "EMRES", EM, 10.0, ()), (11, PROTON, "EMDIS", EM, 10.0, ()))),
}
# Algorithms GENIE averages over thrown nucleons below 10 GeV: their native response is noisy.
NOISY = ("NievesQELCCPXSec", "LwlynSmithQELCCPXSec", "EmpiricalMECPXSec2015")
NOISY_MEAN, NOISY_KNOT = 5e-3, 3e-2


def tune_dir(name):
    return "_".join(name.lower().split("_")[:2])


def channels(spec):
    """Built channels per run, as {(probe, target): TuneModel restricted to the spec's generators}."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from genie_diff_scanner.tunes import build_tune
    models = {}
    for probe, target, *_ in spec["runs"]:
        if (probe, target) not in models:
            models[(probe, target)] = build_tune(spec["tune"], probe, target, generators=spec["generators"], strict=False)
    return models


def xml_files(tune):
    """{basename: resolved path} for every XML file the tune can read."""
    names = {p.name for directory in (DEFAULT_CONFIG_ROOT, *tune.search_path) for p in pathlib.Path(directory).glob("*.xml")}
    found = {}
    for name in sorted(names):
        try:
            found[name] = tune.file(name)
        except Exception:
            continue
    return found


def chain_files(tune, algorithm, seen=None):
    """XML basenames of an algorithm and every sub-algorithm it selects."""
    seen = set() if seen is None else seen
    if isinstance(algorithm, str) and " -> " in algorithm:      # a routing algorithm and the one it routed to
        for part in algorithm.split(" -> "):
            chain_files(tune, part.strip(), seen)
        return seen
    if not isinstance(algorithm, str) or not algorithm.startswith("genie::") or algorithm in seen:
        return seen
    seen.add(algorithm)
    try:
        registry = tune.algorithm(algorithm)
    except Exception:
        return seen
    for value in registry.values():
        chain_files(tune, value, seen)
    return seen


def movable(spec):
    """Keys to move, with the files to edit: float parameters of the selected
    channels held by CommonParam.xml or by an XML file of the channel's own
    algorithm chain (a copy in another algorithm's file is not what GENIE reads
    here). A key GENIE reads with GetParamDef and finds in no file is inserted
    when the spec says where; otherwise it is reported as not moved."""
    tune = resolve_tune(spec["tune"])
    files = xml_files(tune)
    texts = {name: path.read_text(encoding="latin-1") for name, path in files.items()}
    keys, skipped = {}, {}
    for (probe, target), model in channels(spec).items():
        for channel in model.channels.values():
            algorithms = chain_files(tune, channel.algorithm)
            try:
                algorithms |= chain_files(tune, "/".join(tune.nuclear_model(target)))
            except Exception:
                pass
            allowed = {"CommonParam.xml"} | {a.split("/")[0].replace("genie::", "") + ".xml" for a in algorithms}
            for key, value in channel.parameters.items():
                if key in keys or key in skipped:
                    continue
                if not isinstance(value, float) or value == 0.0:
                    skipped[key] = "zero or not a float"
                    continue
                if key.endswith("IntegralNuclearInfluenceCutoffEnergy"):
                    skipped[key] = "numerical switch; the compared energies are away from it"
                    continue
                anywhere = [n for n, t in texts.items() if re.search(r'name\s*=\s*"%s"' % re.escape(key), t)]
                holders = [n for n in anywhere if n in allowed]
                if not holders and key in spec.get("insert", {}):
                    holders = [("insert", *spec["insert"][key], value)]
                if not holders:
                    skipped[key] = (f"only in files this channel does not read ({', '.join(anywhere)})" if anywhere
                                    else "not an XML key (renamed per consumer or derived)")
                    continue
                keys[key] = holders
    return keys, skipped


def write_moved(spec, factors, directory, extra):
    """Copy every file holding a moved key into `directory`, scaling each occurrence by its factor."""
    tune = resolve_tune(spec["tune"])
    directory.mkdir(parents=True, exist_ok=True)
    keys, _ = movable(spec)
    edited = {}
    for key, factor in factors.items():
        for name in keys[key]:
            if isinstance(name, tuple):          # ("insert", file, param set, nominal): add the key GENIE defaults
                _, name, config, nominal = name
                text = edited.get(name) or tune.file(name).read_text(encoding="latin-1")
                opening = re.search(r'<param_set\s+name\s*=\s*"%s"\s*>' % re.escape(config), text)
                if opening is None:
                    raise KeyError(f"no param_set {config} in {name}")
                line = f'\n    <param type="double" name="{key}"> {nominal * factor!r} </param>'
                edited[name] = text[:opening.end()] + line + text[opening.end():]
                continue
            text = edited.get(name) or tune.file(name).read_text(encoding="latin-1")
            pattern = re.compile(r'(<param\s+type\s*=\s*"double"\s+name\s*=\s*"%s"\s*>)\s*([^<]*?)\s*(</param>)' % re.escape(key))
            edited[name] = pattern.sub(lambda m: f"{m.group(1)} {float(m.group(2)) * factor!r} {m.group(3)}", text)
    for name, text in edited.items():
        (directory / name).write_text(text, encoding="latin-1")
    for path in extra:
        (directory / path.name).write_text(pathlib.Path(path).read_text(encoding="latin-1"), encoding="latin-1")


def jitter(spec, seed, amplitude=0.05):
    keys, _ = movable(spec)
    rng = np.random.default_rng(seed)
    return {key: float(1 + amplitude * rng.uniform(-1, 1)) for key in sorted(keys)}


def run_native(name, seed, workers):
    spec = SPECS[name]
    base = REPO / "out/native" / name
    factors = jitter(spec, seed)
    (base).mkdir(parents=True, exist_ok=True)
    (base / f"factors-{seed}.json").write_text(json.dumps(factors, indent=1))
    jobs = []
    for probe, target, generator_list, _, emax, extra in spec["runs"]:
        for label, moved in (("nominal", None), (f"jitter-{seed}", factors)):
            jobs.append((probe, target, generator_list, emax, extra, label, moved))
    started = time.time()

    def one(job):
        probe, target, generator_list, emax, extra, label, moved = job
        out = base / label / f"{generator_list}_{probe}_{target}"
        xml = out / "xml"
        if moved or extra:
            write_moved(spec, moved or {}, xml, extra)
        native_spline(spec["tune"], probe, target, generator_list, out, emax=emax,
                      xml_dir=xml if (moved or extra) else None)
        return job

    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, job): job for job in jobs}
        for done in as_completed(futures):
            job = futures[done]
            try:
                done.result()
                state = "done"
            except Exception as error:
                state = f"FAILED {type(error).__name__}: {error}"
            print(f"[{time.time() - started:6.0f} s] {job[5]:10s} {job[2]:11s} probe {job[0]:4d} target {job[1]}: {state}",
                  flush=True)


def _native(directory, probe, target, generator_list):
    """GENIE's spline at its own knots. Interpolating a 30-knot ratio is wrong
    where the response turns on between knots (a cut in q3, a threshold)."""
    from spline_knots import read
    path = directory / f"{generator_list}_{probe}_{target}" / "spline.xml"
    return read(path, strict=False) if path.is_file() else None


def run_compare(name, seed, tolerance, noisy_tolerance):
    sys.path.insert(0, str(REPO / "validation"))
    from check4_matrix import PROCESS, stem
    spec = SPECS[name]
    base = REPO / "out/native" / name
    factors = json.loads((base / f"factors-{seed}.json").read_text())
    models = channels(spec)
    rows, worst = [], {}
    for probe, target, generator_list, wanted_energies, _, _ in spec["runs"]:
        model = models[(probe, target)]
        moved = {k: model.parameters[k] * f for k, f in factors.items() if k in model.parameters}
        native_moved = _native(base / f"jitter-{seed}", probe, target, generator_list)
        native_nominal = _native(base / "nominal", probe, target, generator_list)
        if native_moved is None or native_nominal is None:
            print(f"missing native run {generator_list} {probe} {target}")
            continue
        grid = np.asarray(native_moved["energy_GeV"])
        assert np.allclose(grid, native_nominal["energy_GeV"], rtol=1e-12), "moved and nominal knots differ"
        # GENIE's knots nearest to the wanted energies, so nothing is interpolated.
        pick_index = sorted({int(np.argmin(np.abs(np.log(grid / e)))) for e in wanted_energies})
        energies = grid[pick_index]
        port_moved = {g: np.asarray(v) for g, v in model.components(moved, energies).items()}
        port_nominal = {g: np.asarray(v) for g, v in model.components({}, energies).items()}
        for generator, channel in model.channels.items():
            wanted = PROCESS[generator]
            pick = lambda doc: [np.asarray(c["xsec"]) for c in doc["channels"]
                                if c["channel"] in wanted and stem(c["algorithm"]) == stem(channel.algorithm)]
            a, b = pick(native_moved), pick(native_nominal)
            if not a or not b:
                continue
            a, b = np.sum(a, axis=0), np.sum(b, axis=0)
            limit = noisy_tolerance if (stem(channel.algorithm) in NOISY and target != PROTON) else tolerance
            for i, energy in enumerate(energies):
                na, nb = float(a[pick_index[i]]), float(b[pick_index[i]])
                if not (na > 0 and nb > 0 and port_nominal[generator][i] > 0):
                    continue
                native_response = na / nb
                port_response = float(port_moved[generator][i] / port_nominal[generator][i])
                deviation = port_response / native_response - 1
                rows.append(dict(generator=generator, probe=probe, target=target, energy_GeV=energy,
                                 native_response=native_response, port_response=port_response, deviation=deviation))
                key = f"{generator}|{probe}|{target}"
                entry = worst.setdefault(key, dict(worst=0.0, largest_response=0.0, tolerance=limit))
                entry["worst"] = max(entry["worst"], abs(deviation))
                entry["largest_response"] = max(entry["largest_response"], abs(native_response - 1))
    for key, entry in worst.items():
        if entry["tolerance"] == noisy_tolerance:
            # GENIE averages thrown nucleons: single knots scatter by 1 to 2% even in a ratio.
            generator, probe, target = key.split("|")
            devs = [r["deviation"] for r in rows if r["generator"] == generator and str(r["probe"]) == probe
                    and str(r["target"]) == target]
            entry["mean"] = float(np.mean(devs))
            entry["rule"] = f"noisy: |mean| <= {NOISY_MEAN}, every knot <= {NOISY_KNOT}"
            entry["state"] = "pass" if abs(entry["mean"]) <= NOISY_MEAN and entry["worst"] <= NOISY_KNOT else "fail"
        else:
            entry["state"] = "pass" if entry["worst"] <= entry["tolerance"] else "fail"
    ignored = sorted(set(factors) - {k for m in models.values() for k in m.parameters})
    _, skipped = movable(spec)
    out = dict(tune=spec["tune"], spec=name, seed=seed, factors=factors, not_moved=skipped, ignored_by_port=ignored,
               compared="sigma(moved)/sigma(nominal), port over native, at GENIE's own knots nearest the listed energies",
               results=worst, rows=rows)
    path = REPO / "validation" / tune_dir(spec["tune"]) / f"jittered_{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    for key, entry in sorted(worst.items()):
        mean = f" mean {entry['mean']:+.1e}" if "mean" in entry else ""
        print(f"{key:36s} response up to {100 * entry['largest_response']:5.1f}%  worst {entry['worst']:.2e}{mean}  "
              f"{entry['state']} ({entry.get('rule', f'tolerance {entry['tolerance']:g}')})")
    print(f"moved {len(factors)} keys; not moved {len(skipped)}; ignored by port {ignored}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spec", choices=sorted(SPECS))
    ap.add_argument("stage", choices=("keys", "native", "compare"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--noisy-tolerance", type=float, default=1e-2)
    args = ap.parse_args()
    if args.stage == "keys":
        keys, skipped = movable(SPECS[args.spec])
        print(json.dumps(dict(moved={k: v for k, v in keys.items()}, not_moved=skipped), indent=1))
    elif args.stage == "native":
        run_native(args.spec, args.seed, args.workers)
    else:
        run_compare(args.spec, args.seed, args.tolerance, args.noisy_tolerance)
