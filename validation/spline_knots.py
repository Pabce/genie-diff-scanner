"""Reduce a local gmkspl XML to the check-4 reference format at its own knots.

    python validation/spline_knots.py spline.xml out.json

Unlike extract_spline_reference.py nothing is interpolated: the energy grid is
the knot list of the first spline in the file, and every spline must share it
(one gmkspl run for one probe and target does). Use this for tunes without an
official spline; validation/check4_matrix.py then picks its energies among
these knots.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_spline_reference import KNOT, NAME, parse_name  # noqa: E402


def read(xml, strict=True):
    """The spline file as the check-4 reference format, at its own knots.

    With ``strict`` every spline must share one knot list. Otherwise splines
    that start at their own threshold (one per resonance, say) are put on the
    knots of the spline that starts lowest, log-log interpolated and zero below
    their first knot, and the result says so.
    """
    splines, tune, current = defaultdict(list), None, None
    for line in Path(xml).read_text(encoding="latin-1").splitlines():
        m = NAME.search(line)
        if m:
            alg, probe, target, _, channel = parse_name(m.group(1))
            current = (probe, target, alg, channel, len(splines))
            continue
        if "<genie_tune" in line:
            tune = re.search(r'name="([^"]+)"', line).group(1)
        if current is not None and "<knot>" in line:
            k = KNOT.search(line)
            splines[current].append((float(k.group(1)), float(k.group(2))))
    if not splines:
        raise ValueError(f"no splines in {xml}")
    grid = np.asarray([e for e, _ in min(splines.values(), key=lambda k: k[0][0])])
    total = defaultdict(lambda: np.zeros(len(grid)))
    interpolated = False
    for (probe, target, alg, channel, _), knots in splines.items():
        energies, values = np.asarray([e for e, _ in knots]), np.asarray([x for _, x in knots])
        if len(energies) != len(grid) or not np.allclose(energies, grid, rtol=1e-9):
            if strict:
                raise ValueError(f"spline {alg} {channel} does not share the first spline's knots")
            interpolated = True
            positive = values > 0
            on_grid = np.zeros(len(grid))
            if positive.sum() >= 2:
                le, lx = np.log(energies[positive]), np.log(values[positive])
                inside = (np.log(grid) >= le[0]) & (np.log(grid) <= le[-1])
                on_grid[inside] = np.exp(np.interp(np.log(grid[inside]), le, lx))
            values = on_grid
        total[(probe, target, alg, channel)] += values
    return dict(tune=tune, units="GeV^-2 per target", source=str(Path(xml).resolve()), interpolated=interpolated,
                energy_GeV=grid.tolist(),
                channels=[dict(probe=p, target=t, algorithm=a, channel=c, xsec=v.tolist())
                          for (p, t, a, c), v in sorted(total.items())])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xml")
    ap.add_argument("out")
    args = ap.parse_args()
    try:
        out = read(args.xml)
    except ValueError as error:
        raise SystemExit(str(error))
    grid = out["energy_GeV"]
    tune = out["tune"]
    Path(args.out).write_text(json.dumps(out))
    print(f"{tune}: {len(out['channels'])} channels at {len(grid)} knots -> {args.out}")


if __name__ == "__main__":
    main()
