"""Evaluate one channel of a tune and compare with the reduced official spline.

    python validation/g18_10a/probe_channel.py QEL-NC --probe 14 --target 1000060120 --energies 1 5

Meant to be run through scripts/memguard.py so its peak memory is reported.
"""
import argparse
import json
import pathlib
import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation" / "g18_10a"))
from assemble_census import CHANNELS  # noqa: E402
from genie_diff_scanner.tunes import build_channel, resolve_tune  # noqa: E402

LABEL = {"COH-CC-PION": "COH-CC", "COH-NC-PION": "COH-NC"}


def spline(generator, probe, target, energy):
    stem, chan = CHANNELS[LABEL.get(generator, generator)]
    name = "spline_free.json" if target in (1000010010, 1000000010) else "spline_nuclei.json"
    doc = json.loads((ROOT / "out/tune-census/g18_10a" / name).read_text())
    grid = np.asarray(doc["energy_GeV"])
    for c in doc["channels"]:
        if stem in c["algorithm"] and c["channel"] == chan and c["probe"] == probe and c["target"] == target:
            x = np.asarray(c["xsec"])
            if np.interp(np.log(energy), np.log(grid), x) <= 0:
                return 0.0
            return float(np.exp(np.interp(np.log(energy), np.log(grid), np.log(np.maximum(x, 1e-300)))))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generator")
    ap.add_argument("--tune", default="G18_10a_02_11a")
    ap.add_argument("--probe", type=int, default=14)
    ap.add_argument("--target", type=int, default=1000060120)
    ap.add_argument("--energies", type=float, nargs="+", default=[1.0, 5.0])
    ap.add_argument("--accuracy", type=float, default=1e-3)
    ap.add_argument("--jvp", default=None, help="parameter to differentiate, checked against finite differences")
    args = ap.parse_args()
    tune = resolve_tune(args.tune)
    t0 = time.time()
    channel = build_channel(tune, args.generator, args.probe, args.target, accuracy=args.accuracy)
    if channel is None:
        print(f"{args.generator}: absent for probe {args.probe} target {args.target}")
        return
    energies = np.asarray(args.energies)
    values = np.asarray(channel.sigma(dict(channel.parameters), energies))
    t1 = time.time()
    again = np.asarray(channel.sigma(dict(channel.parameters), energies))
    t2 = time.time()
    print(f"{args.generator} [{channel.algorithm}] {len(channel.parameters)} parameters, "
          f"{len(channel.differentiable)} differentiable; first call {t1 - t0:.1f} s, warm {t2 - t1:.2f} s")
    for e, v in zip(energies, values):
        ref = spline(args.generator, args.probe, args.target, e) if args.tune == "G18_10a_02_11a" else None
        ratio = f"port/spline {v / ref:.5f}" if ref else "no reference"
        print(f"  E={e:6.2f}  sigma={v:.6e}  {ratio}")
    assert np.allclose(values, again, rtol=1e-12)
    if args.jvp:
        key = args.jvp
        base = dict(channel.parameters)
        t3 = time.time()
        _, tangent = jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (float(base[key]),), (1.0,))
        t4 = time.time()
        h = 1e-4 * abs(base[key])
        fd = (np.asarray(channel.sigma({**base, key: base[key] + h}, energies)) -
              np.asarray(channel.sigma({**base, key: base[key] - h}, energies))) / (2 * h)
        print(f"  d/d{key}: AD {np.asarray(tangent)}  FD {fd}  ({t4 - t3:.1f} s)")


if __name__ == "__main__":
    main()
