#!/usr/bin/env python3
"""Bounded, checkpointed native qualification of the NuElectron vertical slice."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.inventory.native import atomic_json, validate_native_environment, verify_nominal_xml_precedence
from genie_diff_scanner.models.leptonic import (ELECTRON_MASS, FERMI_CONSTANT, nu_electron_dy,
    nu_electron_native_total, nu_electron_full_support_total, nu_electron_y_support,
    nu_electron_integral, nu_electron_recoil_bin)
from genie_diff_scanner.models.leptonic import (imd_annihilation_dy, imd_annihilation_y_support,
    imd_annihilation_threshold, imd_annihilation_native_total, imd_annihilation_full_support_total)

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path(os.environ.get("GENIE", "/Users/pbarham/opt/genie-dev"))
PROBES = (12, -12, 14, -14, 16, -16)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_annihilation(native):
    threshold = float(imd_annihilation_threshold())
    energies = [.5*threshold, threshold-.01, threshold, threshold+.01, 12., 20., 100., 1000.]
    rows = []
    for energy in energies:
        lo, hi = map(float, imd_annihilation_y_support(energy))
        for fraction in (-.01,.01,.25,.75,.99,1.01):
            rows.append((1000010010,-12,energy,lo+fraction*(hi-lo),0,int(fraction==.25)))
    for target,assume in ((1000060120,0),(1000180400,0),(1000060120,1),(11,1)):
        rows.append((target,-12,20.,.2,assume,1))
    base = native(rows, model="IMDAnnihilationPXSec")
    data, meta = base[1:], base[0]
    if set(meta["registry"]) != {"XSec-Integrator"}:
        raise AssertionError("Unreviewed IMD annihilation registry dependency")
    e, y = jnp.array([r[2] for r in rows]), jnp.array([r[3] for r in rows])
    counts = jnp.array([1 if r[4] else d["target_Z"] for r,d in zip(rows,data)])
    fn = jax.jit(lambda energy, coordinate, count: imd_annihilation_dy({},energy,coordinate,electrons=count))
    prediction = np.asarray(fn(e,y,counts))
    reference = np.array([d["value"] for d in data])
    np.testing.assert_allclose(prediction,reference,rtol=3e-13,atol=1e-27)
    totals = []
    for row,d in zip(rows,data):
        if not row[-1]:continue
        actual=float(imd_annihilation_native_total({},row[2],electrons=d["target_Z"],final_lepton_mass=meta["pdg_muon_mass"]))
        np.testing.assert_allclose(actual,d["native_total"],rtol=3e-12,atol=1e-27)
        totals.append(dict(energy_GeV=row[2],target=row[0],assume_free=bool(row[4]),native=d["native_total"],standalone=actual))
    numerical=[]
    for overrides in ({"gsl-relative-tolerance":1e-7,"gsl-max-eval":100000},{"gsl-integration-type":"non_adaptive"}):
        changed=native(rows,overrides,model="IMDAnnihilationPXSec")
        np.testing.assert_allclose([d["value"] for d in changed[1:]],reference,rtol=2e-14,atol=1e-27)
        np.testing.assert_allclose([d["native_total"] for d in changed[1:]],[d["native_total"] for d in data],rtol=3e-12,atol=1e-27)
        numerical.append(dict(overrides=overrides,status="stable_at_sampled_points"))
    integral_rows, specs=[],[]
    for energy in (threshold+.01,12.,20.,1000.):
        lo,hi=map(float,imd_annihilation_y_support(energy))
        for order in (4,8):
            x,w=np.polynomial.legendre.leggauss(order)
            start=len(integral_rows)
            integral_rows.extend((1000010010,-12,energy,float(y),0,0) for y in (lo+hi)/2+(hi-lo)/2*x)
            specs.append((start,energy,lo,hi,order,w))
    values=native(integral_rows,model="IMDAnnihilationPXSec")
    integrals=[]
    for start,energy,lo,hi,order,w in specs:
        expected=float(np.dot(w,[d["value"] for d in values[start+1:start+order+1]])*(hi-lo)/2)
        actual=float(imd_annihilation_full_support_total({},energy))
        np.testing.assert_allclose(actual,expected,rtol=5e-13,atol=1e-28)
        integrals.append(dict(energy_GeV=energy,order=order,native=expected,standalone=actual))
    boundary_rows=[]
    for energy in (threshold+.01,20.,1000.):
        lo,hi=map(float,imd_annihilation_y_support(energy))
        for y in (np.nextafter(lo,-np.inf),lo,np.nextafter(lo,np.inf),np.nextafter(hi,-np.inf),hi,np.nextafter(hi,np.inf)):
            boundary_rows.append((1000010010,-12,energy,float(y),0,0))
    boundary=native(boundary_rows,model="IMDAnnihilationPXSec")
    for row,d in zip(boundary_rows,boundary[1:]):
        np.testing.assert_allclose(imd_annihilation_dy({},row[2],row[3]),d["value"],rtol=3e-13,atol=1e-27)
    fn(e,y,counts).block_until_ready();times=[]
    for _ in range(20):
        start=time.perf_counter();fn(e,y,counts).block_until_ready();times.append(time.perf_counter()-start)
    return dict(schema_version=1,model="IMDAnnihilationPXSec",complete_for_declared_slice=True,full_P17_complete=False,
        differential_points=len(rows),max_absolute_value_error=float(np.max(abs(prediction-reference))),
        native_totals=totals,numerical_controls=numerical,raw_measure_integrals=integrals,support_boundary_points=len(boundary_rows),
        active_xml_physics_parameters=[],xml_gradient_disposition="No active XML physics controls in native source; unsupported selections raise, not zero columns.",
        threshold_GeV=threshold,qualification_domain=dict(probe=-12,current="CC",energies_GeV=energies,targets=[1000010010,1000060120,1000180400,11]),
        warm_batch_values=len(rows),warm_batch_median_s=float(np.median(times)),
        limitations=["Native-total clone/Z and restricted-y conventions are explicit; free-electron full-support total remains separate.",
                     "Reversed native total bounds just above threshold are rejected as invalid.",
                     "Bardin radiative IMD is not implemented by this annihilation kernel.",
                     "Sampled qualification, not all P17 families or tune closure."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("NuElectronPXSec","IMDAnnihilationPXSec"),default="NuElectronPXSec")
    args = parser.parse_args()
    validate_native_environment(GENIE)
    if os.environ.get("GENIE_PDG_TABLE"):
        parser.error("An explicit PDG overlay needs a separate reference profile")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    binary = ROOT / "out/reference/leptonic"
    source = GENIE / "src"
    paths = [binary, ROOT / "reference/leptonic.cxx", ROOT / "reference/catalogue_json.h"]
    paths += [source / p for p in ("Framework/Conventions/Constants.h", "Framework/Conventions/Units.h",
        "Framework/Conventions/Controls.h", "Framework/Interaction/KPhaseSpace.cxx",
        "Framework/Interaction/Interaction.cxx", "Framework/Interaction/Target.cxx",
        "Framework/Algorithm/Algorithm.cxx", "Framework/Algorithm/AlgConfigPool.cxx",
        "Framework/Utils/XmlParserUtils.cxx", "Framework/Utils/TuneId.cxx",
        "Framework/ParticleData/PDGLibrary.cxx", "Framework/Numerical/GSLUtils.cxx",
        "Physics/XSectionIntegration/GSLXSecFunc.cxx", "Physics/NuElectron/EventGen/NuEInteractionListGenerator.cxx")]
    paths += list((source / "Physics/NuElectron/XSection").glob("*.[ch]*"))
    paths += list((GENIE / "config").rglob("*.xml"))
    paths += list((GENIE / "lib").glob("*.dylib"))
    paths += [GENIE / "data/evgen/catalogues/pdg/genie_pdg_table.txt"]
    identity = dict(genie=str(GENIE), commit=subprocess.check_output(["git", "-C", str(GENIE), "rev-parse", "HEAD"], text=True).strip(),
                    files={str(p.resolve()): sha(p) for p in paths if p.is_file()},
                    environment={k: os.environ.get(k) for k in ("GENIE", "ROOTSYS", "DYLD_LIBRARY_PATH", "GXMLPATH", "GALGCONF", "GENIE_PDG_TABLE")},
                    reference_profile="G21_11a_00_000:no_ambient_overlays:direct_algorithms:no_skip_bits")
    if identity["commit"] != "b230cbdd6b35bedcd0725cd0962a9ff57d58d695":
        raise RuntimeError("Pinned GENIE commit changed")
    if (out / "identity.json").exists() and json.loads((out / "identity.json").read_text()) != identity:
        raise RuntimeError("Native identity changed; preserve this snapshot and use a fresh output")
    atomic_json(out / "identity.json", identity)
    identity_hash = digest(identity)
    calls, native_seconds = 0, 0.
    started = time.monotonic()

    def native(rows, overrides=None, model="NuElectronPXSec"):
        nonlocal calls, native_seconds
        request = dict(identity=identity_hash, model=model, rows=[list(r) for r in rows], overrides=overrides or {})
        key = digest(request)
        receipt_file, archive = cache / (key + ".json"), cache / (key + ".json.gz")
        if receipt_file.exists():
            receipt = json.loads(receipt_file.read_text())
            if receipt["request"] != request or sha(archive) != receipt["output_sha256"]:
                raise ValueError("Native checkpoint request/output mismatch")
            for p, expected in receipt["loaded_image_hashes"].items():
                if sha(p) != expected:
                    raise ValueError(f"Native loaded image changed: {p}")
            return json.loads(gzip.decompress(archive.read_bytes()))
        attempt = cache / (key + f"-attempt-{len(list(cache.glob(key + '-attempt-*'))) + 1:03d}")
        attempt.mkdir()
        inp, raw, log = attempt / "input.txt", attempt / "native.jsonl", attempt / "stdout.log"
        inp.write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))
        command = [str(binary), model, str(inp), str(raw)] + [f"{k}={v}" for k, v in sorted((overrides or {}).items())]
        print(f"Native leptonic config {calls + 1}: {model}, {len(rows)} points, overrides={overrides or {}}", flush=True)
        start = time.monotonic()
        with log.open("w") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            while True:
                try:
                    code = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    print(f"Native leptonic still active ({time.monotonic()-start:.0f}s), {log}", flush=True)
                    if time.monotonic() - start > 120:
                        process.kill(); process.wait()
                        raise TimeoutError("Native leptonic timeout; partial attempt preserved")
        if code:
            raise RuntimeError(f"Native leptonic failure {code}; preserved {attempt}")
        parsed = [json.loads(line) for line in raw.read_text().splitlines()]
        if len(parsed) != len(rows) + 1:
            raise ValueError("Incomplete native leptonic output")
        verify_nominal_xml_precedence(GENIE, "G21_11a_00_000", {"CommonParam.xml": parsed[0]["resolved_common_param"]})
        if not all(np.isfinite(r["value"]) and np.isfinite(r["native_total"]) for r in parsed[1:]):
            raise ValueError("Nonfinite native leptonic output")
        temp = archive.with_suffix(".tmp")
        temp.write_bytes(gzip.compress(json.dumps(parsed, separators=(",", ":")).encode(), mtime=0)); temp.replace(archive)
        elapsed = time.monotonic() - start
        atomic_json(receipt_file, dict(request=request, output_sha256=sha(archive), command=command,
            seconds=elapsed, loaded_image_hashes={p: sha(p) for p in parsed[0]["loaded_images"] if Path(p).is_file()},
            attempt=str(attempt.relative_to(out))))
        calls += 1; native_seconds += elapsed
        return parsed

    if args.model == "IMDAnnihilationPXSec":
        summary=validate_annihilation(native)
        summary.update(identity_hash=identity_hash,reference_profile=identity["reference_profile"],
            timing=dict(new_native_configs=calls,new_native_seconds=native_seconds,elapsed_s=time.monotonic()-started))
        atomic_json(out/"summary.json",summary)
        atomic_json(out/"processing-identity.json",{str(p.relative_to(ROOT)):sha(p) for p in
            [Path(__file__),ROOT/"src/genie_diff_scanner/models/leptonic.py",ROOT/"tests/test_leptonic.py"]})
        print(json.dumps({k:summary[k] for k in ("model","complete_for_declared_slice","timing")},indent=2),flush=True)
        return
    rows = []
    for probe in PROBES:
        for energy in (.0001, .002, .02, 1., 20., 1000.):
            lo, hi = map(float, nu_electron_y_support(energy))
            for fraction in (-.01, .01, .25, .75, .99, 1.01):
                y = lo + fraction * (hi - lo)
                rows.append((1000010010, probe, energy, y, 0, int(energy >= .002 and fraction == .25)))
        for target, assume in ((1000060120, 0), (1000180400, 0), (1000060120, 1), (11, 1)):
            rows.append((target, probe, .02, .3, assume, 1))
    base = native(rows)
    meta = base[0]
    if meta["electron_mass"] != ELECTRON_MASS or meta["fermi_constant"] != FERMI_CONSTANT:
        raise ValueError("Pinned compiled constants differ from standalone defaults")
    angle = meta["registry"]["WeinbergAngle"]["value"]
    groups = [[i for i, r in enumerate(rows) if r[1] == p] for p in PROBES]
    total_indices = [i for i, row in enumerate(rows) if row[-1]]

    def evaluate(theta):
        parameter = {"WeinbergAngle": theta}
        values, totals = [], []
        for probe, indices in zip(PROBES, groups):
            selected = [rows[i] for i in indices]
            energy = jnp.array([r[2] for r in selected])
            y = jnp.array([r[3] for r in selected])
            electrons = jnp.array([1 if r[4] else base[i + 1]["target_Z"] for i, r in zip(indices, selected)])
            values.append(nu_electron_dy(parameter, energy, y, probe=probe, electrons=electrons))
            take = [i for i in indices if rows[i][-1]]
            totals.append(nu_electron_native_total(parameter, jnp.array([rows[i][2] for i in take]), probe=probe,
                electrons=jnp.array([base[i + 1]["target_Z"] for i in take]),
                final_lepton_mass=meta["pdg_electron_mass"]))
        return jnp.concatenate([*values, *totals])

    reference_order = [i for indices in groups for i in indices]
    total_order = [i for indices in groups for i in indices if rows[i][-1]]
    def reference(parsed):
        return np.array([parsed[i + 1]["value"] for i in reference_order]
                        + [parsed[i + 1]["native_total"] for i in total_order])
    fn = jax.jit(evaluate)
    value_reports = []
    derivative_reports = []
    for theta in (angle, .45, .55):
        parsed = base if theta == angle else native(rows, {"WeinbergAngle": theta})
        prediction, expected = np.asarray(fn(theta)), reference(parsed)
        scale = np.maximum(np.abs(expected), 1e-20)
        error = float(np.max(np.abs(prediction - expected) / scale))
        np.testing.assert_allclose(prediction, expected, rtol=2e-12, atol=1e-28)
        value_reports.append(dict(WeinbergAngle=theta, maximum_relative_with_floor=error, values=len(expected)))
        ad = np.asarray(jax.jacfwd(fn)(theta))
        for step in (1e-5, 3e-6):
            minus = reference(native(rows, {"WeinbergAngle": theta - step}))
            plus = reference(native(rows, {"WeinbergAngle": theta + step}))
            fd = (plus - minus) / (2 * step)
            error = float(np.max(np.abs(ad - fd) / scale))
            if error > 1e-7:
                raise AssertionError(f"Native WeinbergAngle gradient error {error}")
            derivative_reports.append(dict(WeinbergAngle=theta, step=step, maximum_derivative_error_over_nominal=error))
        atomic_json(out / "progress.json", dict(model="NuElectronPXSec", value_checks=value_reports,
            derivative_checks=derivative_reports, complete=False, elapsed_s=time.monotonic()-started))

    inactive = []
    for key in ("FermiConstant", "FineStructureConstant"):
        value = meta["registry"][key]["value"] * 1.2
        changed = native(rows, {key: value})
        np.testing.assert_array_equal(reference(changed), reference(base))
        inactive.append(dict(key=key, perturbed_value=value, status="inherited_registry_entry_not_read_by_kernel"))
    numerical = []
    for overrides in ({"gsl-relative-tolerance": 1e-7, "gsl-max-eval": 100000}, {"gsl-integration-type": "non_adaptive"}):
        changed = native(rows, overrides)
        np.testing.assert_allclose(reference(changed), reference(base), rtol=2e-12, atol=1e-28)
        numerical.append(dict(overrides=overrides, status="native_total_stable_at_sampled_points"))

    # Independent native integrals of the raw differential measure, including
    # negative-y support omitted by the native total provider.
    integral_rows, integral_specs = [], []
    for probe in PROBES:
        for energy in (.0001, .002, .02, 1.):
            lower, upper = map(float, nu_electron_y_support(energy))
            for order in (4, 8):
                x, w = np.polynomial.legendre.leggauss(order)
                nodes = (lower + upper) / 2 + (upper - lower) / 2 * x
                start = len(integral_rows)
                integral_rows.extend((1000010010, probe, energy, float(y), 0, 0) for y in nodes)
                integral_specs.append((start, order, probe, energy, lower, upper, w))
    integral_native = native(integral_rows)
    integral_reports = []
    for start, order, probe, energy, lo, hi, weights in integral_specs:
        expected = float(np.dot(weights, [r["value"] for r in integral_native[start+1:start+order+1]]) * (hi-lo)/2)
        actual = float(nu_electron_full_support_total({"WeinbergAngle": angle}, energy, probe=probe))
        np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=1e-29)
        integral_reports.append(dict(probe=probe, energy_GeV=energy, order=order, native_GeV_minus2=expected,
                                     standalone_GeV_minus2=actual))
    integral_gradient_errors = []
    for step in (1e-5, 3e-6):
        below = native(integral_rows, {"WeinbergAngle": angle - step})
        above = native(integral_rows, {"WeinbergAngle": angle + step})
        for start, order, probe, energy, lo, hi, weights in integral_specs:
            fd_nodes = np.array([(above[i+1]["value"] - below[i+1]["value"]) / (2*step)
                                 for i in range(start, start+order)])
            expected = float(np.dot(weights, fd_nodes) * (hi-lo)/2)
            actual = float(jax.grad(lambda a: nu_electron_full_support_total({"WeinbergAngle": a}, energy, probe=probe))(angle))
            denominator = max(abs(float(nu_electron_full_support_total({"WeinbergAngle": angle}, energy, probe=probe))), 1e-20)
            error = abs(actual - expected) / denominator
            if error > 1e-7:
                raise AssertionError(f"Native full-measure XML derivative error {error}")
            integral_gradient_errors.append(error)
    bin_rows, bin_specs = [], []
    for probe in PROBES:
        for energy, tlo, thi, clo, chi in ((.002,.0001,.0015,.4,.8),(.02,.002,.01,.85,.98),(1.,.1,.8,.98,1.)):
            me = meta["electron_mass"]
            def t_of_cos(c):
                return 2*me*energy**2*c*c/(me*(2*energy+me)+energy**2*(1-c*c))
            lower, upper = max(tlo, t_of_cos(clo)), min(thi, t_of_cos(chi))
            ylo, yhi = 1-(upper+me)/energy, 1-(lower+me)/energy
            x,w = np.polynomial.legendre.leggauss(8)
            start = len(bin_rows)
            bin_rows.extend((1000010010,probe,energy,float(y),0,0) for y in (ylo+yhi)/2+(yhi-ylo)/2*x)
            bin_specs.append((start,probe,energy,tlo,thi,clo,chi,ylo,yhi,w))
    bin_native = native(bin_rows)
    bin_reports = []
    for start,probe,energy,tlo,thi,clo,chi,ylo,yhi,w in bin_specs:
        expected = float(np.dot(w,[r["value"] for r in bin_native[start+1:start+9]])*(yhi-ylo)/2)
        actual = float(nu_electron_recoil_bin({"WeinbergAngle":angle},energy,tlo,thi,probe=probe,cosine_lower=clo,cosine_upper=chi))
        np.testing.assert_allclose(actual,expected,rtol=3e-14,atol=1e-29)
        bin_reports.append(dict(probe=probe,energy_GeV=energy,recoil_bin_GeV=[tlo,thi],cosine_bin=[clo,chi],native=expected,standalone=actual))
    # Explicit support edges and adjacent representable numbers, no smoothing.
    boundary_rows = []
    for probe in PROBES:
        for energy in (.002, 1., 1000.):
            lo, hi = map(float, nu_electron_y_support(energy))
            for y in (np.nextafter(lo, -np.inf), lo, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf), hi, np.nextafter(hi, np.inf)):
                boundary_rows.append((1000010010, probe, energy, float(y), 0, 0))
    boundaries = native(boundary_rows)
    boundary_errors = []
    for row, native_row in zip(boundary_rows, boundaries[1:]):
        actual = float(nu_electron_dy({"WeinbergAngle": angle}, row[2], row[3], probe=row[1]))
        expected = native_row["value"]
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-28)
        boundary_errors.append(abs(actual-expected))

    # Independent generic GEVGDriver oracle from the root integrator, when present.
    independent_path = ROOT / "audit/full-port-execution-2026-10-31/oracle/numu-electron/attempt-001/native.json"
    independent = None
    if independent_path.exists():
        generic = json.loads(independent_path.read_text())
        for point in generic["points"]:
            actual = float(nu_electron_dy({"WeinbergAngle": angle}, generic["energy_GeV"], point["coordinates"][0], probe=generic["probe"])) * meta["nb_per_GeV2"]
            np.testing.assert_allclose(actual, point["value_nb_native_measure"], rtol=2e-14)
        independent = dict(path=str(independent_path.relative_to(ROOT)), sha256=sha(independent_path), points=len(generic["points"]))

    # Warm standalone batch runtime; no native callbacks participate.
    fn(angle).block_until_ready()
    times = []
    for _ in range(20):
        start=time.perf_counter(); fn(angle).block_until_ready(); times.append(time.perf_counter()-start)
    summary = dict(schema_version=1, model="NuElectronPXSec", reference_profile=identity["reference_profile"],
        complete_for_declared_slice=True, full_P17_complete=False, identity_hash=identity_hash,
        values=value_reports, active_xml_gradients=derivative_reports, inactive_registry_controls=inactive,
        numerical_controls=numerical, raw_measure_integrals=integral_reports,
        max_raw_measure_xml_derivative_error_over_nominal=max(integral_gradient_errors), recoil_bins=bin_reports,
        support_boundary_points=len(boundary_rows), max_boundary_absolute_error=max(boundary_errors),
        independent_generic_oracle=independent,
        qualification_domain=dict(probes=list(PROBES), point_energy_GeV=[.0001,.002,.02,1.,20.,1000.],
            native_total_energy_GeV=[.002,.02,1.,20.,1000.], WeinbergAngle=[.45,angle,.55],
            targets=[1000010010,1000060120,1000180400,11], density="dσ/dy_native in GeV^-2; no ordinary 2D recoil density"),
        timing=dict(new_native_configs=calls, new_native_seconds=native_seconds, elapsed_s=time.monotonic()-started,
                    warm_batch_values=len(reference(base)), warm_batch_median_s=float(np.median(times))),
        limitations=["Sampled values/derivatives, not continuous-domain proof or tune closure.",
            "Native total bounds omit part of raw differential support, especially at low energy.",
            "Native Integral clones Interaction without the free-electron flag; native totals use Z even for assume-free requests. Direct target PDG=11 has native total zero and is not qualified as a physical free-electron total.",
            "Reversed native total bounds at E approximately below electron mass are rejected.",
            "Other P17 families, including radiative IMD, remain separate work."])
    atomic_json(out / "summary.json", summary)
    atomic_json(out / "processing-identity.json", {str(p.relative_to(ROOT)): sha(p) for p in
        [Path(__file__), ROOT / "src/genie_diff_scanner/models/leptonic.py", ROOT / "tests/test_leptonic.py"]})
    print(json.dumps({k:summary[k] for k in ("model","complete_for_declared_slice","timing")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
