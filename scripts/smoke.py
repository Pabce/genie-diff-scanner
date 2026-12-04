"""Installation smoke check: a G18_10a numu-C12 total (GeV^-2 per nucleus) and its derivative
in two parameters.

    python scripts/memguard.py --limit-gb 8 -- python scripts/smoke.py      (any machine)
    scripts/lxplus/run.sh python scripts/smoke.py                          (lxplus)

Prints the GENIE tree in use, the per-channel totals at three energies, a two-column Jacobian of the summed
total, and the build and evaluation times. A second run reuses the XLA compilation cache and is faster.
"""
import json
import time

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from genie_diff_scanner.genie_paths import genie_config_root, genie_data_root  # noqa: E402
from genie_diff_scanner.tunes import build_tune  # noqa: E402

TUNE, NUMU, C12 = "G18_10a_02_11a", 14, 1000060120
GENERATORS = ("QEL-CC", "MEC-CC", "RES-CC")
ENERGIES = (1.0, 2.0, 5.0)


def main():
    started = time.time()
    model = build_tune(TUNE, NUMU, C12, generators=GENERATORS)
    built = time.time()
    totals = {k: np.asarray(v).tolist() for k, v in model.components(energies=ENERGIES).items()}
    valued = time.time()
    wrt = ("QEL-Ma", "RES-Ma")
    jacobian = np.asarray(model.jacobian(wrt, energies=ENERGIES))
    done = time.time()
    print(json.dumps(dict(
        host=__import__("socket").gethostname(), jax=jax.__version__, devices=[str(d) for d in jax.devices()],
        cache=jax.config.jax_compilation_cache_dir, genie_config=str(genie_config_root()),
        genie_data=str(genie_data_root()), tune=TUNE, probe=NUMU, target=C12, energies_GeV=ENERGIES,
        totals_per_GeV2=totals, jacobian_wrt=wrt, jacobian=jacobian.tolist(),
        seconds=dict(build=round(built - started, 1), values=round(valued - built, 1),
                     jacobian=round(done - valued, 1))), indent=1))


if __name__ == "__main__":
    main()
