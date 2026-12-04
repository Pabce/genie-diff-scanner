"""Worst deviation of every G18_10a channel from the reduced official spline.

    scripts/memguard.py --limit-gb 6 -- .venv/bin/python validation/g18_10a/spline_table.py

Writes validation/g18_10a/spline_summary.json; docs/TUNE_STATUS.md quotes it.
"""
import json
import pathlib
import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation" / "g18_10a"))
from probe_channel import spline  # noqa: E402
from genie_diff_scanner.tunes import build_channel, resolve_tune  # noqa: E402

C12, PROTON = 1000060120, 1000010010
ENERGIES = np.asarray([0.5, 0.7, 1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 30.0])
GENERATORS = ("QEL-CC", "QEL-NC", "MEC-CC", "MEC-NC", "RES-CC", "RES-NC", "DIS-CC", "DIS-NC", "DIS-CC-CHARM",
              "COH-CC-PION", "COH-NC-PION", "QEL-CC-CHARM", "QEL-CC-LAMBDA", "NUE-EL", "IMD", "DFR-CC", "DFR-NC")


def main():
    tune = resolve_tune("G18_10a_02_11a")
    out = {}
    for generator in GENERATORS:
        target = PROTON if generator.startswith("DFR") else C12
        for probe in (14, -14):
            channel = build_channel(tune, generator, probe, target)
            if channel is None:
                continue
            values = np.asarray(channel.sigma(dict(channel.parameters), ENERGIES))
            started = time.time()
            channel.sigma(dict(channel.parameters), ENERGIES)
            warm = (time.time() - started) / len(ENERGIES)
            rows = []
            for energy, value in zip(ENERGIES, values):
                reference = spline(generator, probe, target, float(energy))
                if reference:
                    rows.append((float(energy), float(value / reference - 1)))
            out[f"{generator}|{probe}"] = dict(target=target, warm_seconds_per_energy=warm, deviation=rows)
            text = "  ".join(f"{e:g}:{100 * d:+.3f}%" for e, d in rows)
            print(f"{generator:14s} {probe:4d}  warm {1000 * warm:7.1f} ms/E   {text}", flush=True)
        jax.clear_caches()
    (ROOT / "validation/g18_10a/spline_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
