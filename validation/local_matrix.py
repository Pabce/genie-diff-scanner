"""Check 4 on the standard targets for a tune without an official spline.

GENIE's splines are made locally (gmkspl, GXMLPATH cleared, no overrides) for
one generator list on every standard target, then compared with this library
at their own knots by validation/check4_matrix.py.

    python validation/local_matrix.py g18_10i native     # gmkspl, two at a time
    scripts/memguard.py --limit-gb 6 -- .venv/bin/python validation/local_matrix.py g18_10i compare

Native outputs go to out/native/<spec>_matrix/; the summary to
validation/<tune dir>/matrix_summary.json.
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "validation"))
from native_spline import native_spline  # noqa: E402

TARGETS = (1000010010, 1000000010, 1000060120, 1000080160, 1000180400, 1000260560)
SPECS = {
    "g18_10i": dict(tune="G18_10i_00_000", list="CCQE", generators=("QEL-CC",), probes=(12, -12, 14, -14),
                    emax=100.0, knots=41),
    "gem21_11a": dict(tune="GEM21_11a_00_000", list="EMQE+EMMEC", generators=("QEL-EM", "MEC-EM"), probes=(11,),
                      emax=10.0, knots=30),
}


def cases(spec):
    return [(p, t) for p in spec["probes"] for t in TARGETS]


def run_native(name, workers):
    spec = SPECS[name]
    base = REPO / "out/native" / f"{name}_matrix"
    started = time.time()

    def one(case):
        probe, target = case
        native_spline(spec["tune"], probe, target, spec["list"], base / f"{probe}_{target}",
                      emax=spec["emax"], knots=spec["knots"])
        return case

    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, c): c for c in cases(spec)}
        for done in as_completed(futures):
            case = futures[done]
            try:
                done.result()
                state = "done"
            except Exception as error:      # GENIE makes nothing for an absent channel; reported, not fatal
                state = f"FAILED {type(error).__name__}: {error}"
            print(f"[{time.time() - started:6.0f} s] probe {case[0]:4d} target {case[1]}: {state}", flush=True)


def run_compare(name):
    spec = SPECS[name]
    base = REPO / "out/native" / f"{name}_matrix"
    tune_dir = "_".join(spec["tune"].lower().split("_")[:2])
    summary = REPO / "validation" / tune_dir / "matrix_summary.json"
    for probe, target in cases(spec):
        xml = base / f"{probe}_{target}" / "spline.xml"
        if not xml.is_file():
            print(f"probe {probe} target {target}: no native spline")
            continue
        knots = base / f"{probe}_{target}" / "knots.json"
        made = subprocess.run([sys.executable, str(REPO / "validation/spline_knots.py"), str(xml), str(knots)],
                              capture_output=True, text=True)
        if made.returncode:
            print(f"probe {probe} target {target}: {made.stderr.strip() or made.stdout.strip()}")
            continue
        note = (f"local gmkspl -n {spec['knots']} -e {spec['emax']} --event-generator-list {spec['list']}, "
                "GXMLPATH cleared, default seed, compared at its own knots")
        subprocess.run([sys.executable, str(REPO / "validation/check4_matrix.py"), "--tune", spec["tune"],
                        "--reference", str(knots), "--probe", str(probe), "--target", str(target),
                        "--out", str(summary), "--note", note, "--generators", *spec["generators"]], check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spec", choices=sorted(SPECS))
    ap.add_argument("stage", choices=("native", "compare"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    run_native(args.spec, args.workers) if args.stage == "native" else run_compare(args.spec)
