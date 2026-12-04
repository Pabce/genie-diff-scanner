"""Check 3 at full coverage: every parameter a channel declares differentiable.

For each generator and each key in ``Channel.differentiable``: one jax.jvp
against central finite differences of the same function at two step sizes.

    scripts/memguard.py --limit-gb 6 --timeout 3000 -- .venv/bin/python validation/derivative_sweep.py \\
        [--tune G18_10a_02_11a] [--probe 14] [--target 1000060120] [--energies 1 5] [GENERATOR ...]

With no generators it runs the G18_10a list below. One parameter at a time,
caches cleared as it goes, so memory stays at that of a single channel. Run
heavy channels (Nieves QE, DIS) in a process of their own. Results are merged
into validation/<tune directory>/derivative_summary.json.
A key is reported as
  ok        autodiff and finite differences agree to 1e-3 of the larger, or
            their difference is below 1e-6 of sigma per unit relative change
            of the parameter (a weak dependence where 1e-3 is roundoff),
  inactive  both are below 1e-9 of sigma per unit relative change (no dependence),
  FAIL      anything else.
"""
import argparse
import json
import pathlib
import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = pathlib.Path(__file__).resolve().parents[1]
from genie_diff_scanner.tunes import build_channel, resolve_tune  # noqa: E402

C12, PROTON = 1000060120, 1000010010
CASES = {  # generator: (probe, target, energies)
    "QEL-CC": (14, C12, (1.0, 5.0)), "QEL-NC": (14, C12, (1.0, 5.0)),
    "MEC-CC": (14, C12, (1.0, 5.0)), "MEC-NC": (14, C12, (1.0, 5.0)),
    "RES-CC": (14, C12, (1.0, 5.0)), "RES-NC": (14, C12, (1.0, 5.0)),
    "DIS-CC": (14, C12, (2.0, 15.0)), "DIS-NC": (14, C12, (2.0, 15.0)),
    "COH-CC-PION": (14, C12, (1.0, 5.0)), "COH-NC-PION": (14, C12, (1.0, 5.0)),
    "QEL-CC-CHARM": (14, C12, (5.0, 15.0)), "QEL-CC-LAMBDA": (-14, C12, (1.0, 5.0)),
    "NUE-EL": (14, C12, (1.0, 5.0)), "DFR-CC": (14, PROTON, (2.0, 15.0)), "DFR-NC": (14, PROTON, (2.0, 15.0)),
}


def sweep(tune, generator, probe=None, target=None, energies=None):
    case = CASES.get(generator, (14, C12, (1.0, 5.0)))
    probe = case[0] if probe is None else probe
    target = case[1] if target is None else target
    energies = np.asarray(case[2] if energies is None else energies)
    channel = build_channel(tune, generator, probe, target)
    base = dict(channel.parameters)
    nominal = np.asarray(channel.sigma(base, energies))
    rows = {}
    for count, key in enumerate(channel.differentiable):
        value = float(base[key])
        started = time.time()
        _, tangent = jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (value,), (1.0,))
        tangent = np.asarray(tangent)
        seconds = time.time() - started
        finite = []
        for relative in (1e-3, 1e-4):
            step = relative * abs(value) if value else relative
            finite.append((np.asarray(channel.sigma({**base, key: value + step}, energies)) -
                           np.asarray(channel.sigma({**base, key: value - step}, energies))) / (2 * step))
        scale = abs(value) if value else 1.0
        size = max(np.abs(tangent).max(), np.abs(finite[0]).max(), np.abs(finite[1]).max())
        relative_effect = float(size * scale / np.abs(nominal).max())
        mismatch = min(float(np.abs(tangent - f).max() / size) if size else 0.0 for f in finite)
        close = mismatch < 1e-3 or mismatch * relative_effect < 1e-6
        state = "inactive" if relative_effect < 1e-9 else "ok" if close else "FAIL"
        rows[key] = dict(state=state, mismatch=mismatch, relative_effect=relative_effect, seconds=round(seconds, 2),
                         autodiff=tangent.tolist(), finite=finite[1].tolist())
        print(f"  {generator:14s} {key:34s} {state:8s} mismatch {mismatch:.1e}  "
              f"d ln sigma / d ln p {relative_effect:.2e}  {seconds:.1f} s", flush=True)
        if count % 4 == 3:
            jax.clear_caches()
    undeclared = sorted(set(base) - set(channel.differentiable))
    jax.clear_caches()
    return dict(probe=probe, target=target, energies=energies.tolist(), parameters=rows,
                not_differentiable=undeclared)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("generators", nargs="*")
    ap.add_argument("--tune", default="G18_10a_02_11a")
    ap.add_argument("--probe", type=int, default=None)
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--energies", type=float, nargs="+", default=None)
    args = ap.parse_args()
    wanted = args.generators or list(CASES)
    tune = resolve_tune(args.tune)
    directory = ROOT / "validation" / "_".join(args.tune.split("_")[:2]).lower()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "derivative_summary.json"
    out = json.loads(path.read_text()) if path.is_file() else {}
    for generator in wanted:
        key = generator if args.probe is None and args.target is None else f"{generator}|{args.probe}|{args.target}"
        out[key] = sweep(tune, generator, args.probe, args.target, args.energies)
        path.write_text(json.dumps(out, indent=1))
    print()
    for key, entry in out.items():
        if key.split("|")[0] not in wanted:
            continue
        states = [row["state"] for row in entry["parameters"].values()]
        failed = [k for k, row in entry["parameters"].items() if row["state"] == "FAIL"]
        print(f"{key:28s} ok {states.count('ok'):2d}  inactive {states.count('inactive'):2d}  "
              f"FAIL {len(failed):2d} {failed}  not declared differentiable: {entry['not_differentiable']}")


if __name__ == "__main__":
    main()
