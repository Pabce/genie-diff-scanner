"""G18_10i_00_000: the one channel that differs from G18_10a, and the whole tune.

QEL-CC is genie::NievesQELCCPXSec/ZExp: G18_10a's Nieves model with the
z-expansion axial form factor. This is the untuned 00_000 configuration, so
every other generator is identical (algorithm, every parameter value, the
resonance list) to a channel of another validated tune, listed in IDENTICAL and
checked here. Agreement of QEL-CC with GENIE on the standard targets is in
validation/g18_10i/matrix_summary.json (validation/local_matrix.py).

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_tune_g18_10i.py -q -p no:warnings
"""
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.tunes import build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels.res import _resonances  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402

TUNE = "G18_10i_00_000"
C12, PROTON, NEUTRON = 1000060120, 1000010010, 1000000010
# generator -> the validated tune whose channel this tune's is identical to (validation/status_grid.py)
IDENTICAL = {
    "QEL-NC": "G21_11a_00_000", "MEC-NC": "G21_11a_00_000",
    "RES-CC": "G18_02a_00_000", "RES-NC": "G18_02a_00_000", "DIS-CC": "G18_02a_00_000", "DIS-NC": "G18_02a_00_000",
    "MEC-CC": "G18_10a_02_11a", "COH-CC-PION": "G18_10a_02_11a", "COH-NC-PION": "G18_10a_02_11a",
    "DIS-CC-CHARM": "G18_10a_02_11a", "QEL-CC-CHARM": "G18_10a_02_11a", "QEL-CC-LAMBDA": "G18_02a_00_000",
    "NUE-EL": "G18_10a_02_11a", "IMD": "G18_10a_02_11a", "IMD-ANH": "G18_10a_02_11a",
    "DFR-CC": "G18_10a_02_11a", "DFR-NC": "G18_10a_02_11a",
}

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")


@pytest.fixture(scope="module")
def tune():
    yield resolve_tune(TUNE)
    jax.clear_caches()


def test_quasi_elastic_uses_the_z_expansion(tune):
    channel = build_channel(tune, "QEL-CC", 14, C12)
    assert channel.algorithm == "genie::NievesQELCCPXSec/ZExp"
    for key in ("QEL-Z_A1", "QEL-Z_A2", "QEL-Z_A3", "QEL-Z_A4", "QEL-FA0", "QEL-T0", "QEL-Tcut"):
        assert key in channel.differentiable, key


@pytest.mark.parametrize("probe, target", [(14, C12), (-14, PROTON)])
def test_default_quadrature_is_converged(probe, target, tune):
    energies = np.asarray([0.7, 1.0, 3.0, 20.0])
    coarse = build_channel(tune, "QEL-CC", probe, target)
    fine = build_channel(tune, "QEL-CC", probe, target, accuracy=1e-4)
    a = np.asarray(coarse.sigma(dict(coarse.parameters), energies))
    b = np.asarray(fine.sigma(dict(fine.parameters), energies))
    assert np.allclose(a, b, rtol=2e-3), a / b - 1          # Nieves inner rule, as for G18_10a
    jax.clear_caches()


@pytest.mark.parametrize("key", ["QEL-Z_A1", "QEL-Z_A3", "QEL-FA0", "QEL-Tcut"])
def test_autodiff_matches_finite_differences(key, tune):
    channel = build_channel(tune, "QEL-CC", 14, C12)
    energies = np.asarray([1.0, 20.0])
    base = dict(channel.parameters)
    _, tangent = jax.jvp(lambda x: channel.sigma({**base, key: x}, energies), (float(base[key]),), (1.0,))
    step = 1e-4 * abs(base[key])
    finite = (np.asarray(channel.sigma({**base, key: base[key] + step}, energies)) -
              np.asarray(channel.sigma({**base, key: base[key] - step}, energies))) / (2 * step)
    scale = max(np.abs(finite).max(), np.abs(np.asarray(tangent)).max())
    assert scale > 0
    assert np.allclose(np.asarray(tangent), finite, atol=1e-4 * scale), key


@pytest.mark.parametrize("probe", [14, -14, 12, -12])
def test_other_channels_are_identical_to_validated_ones(probe, tune):
    """Same algorithm, same value of every parameter and the same resonance list:
    the same function, so the checks of that tune's channel apply here."""
    for generator, other_name in IDENTICAL.items():
        other = resolve_tune(other_name)
        target = PROTON if generator.startswith("DFR") else C12
        mine, theirs = build_channel(tune, generator, probe, target), build_channel(other, generator, probe, target)
        if mine is None:
            assert theirs is None, generator
            continue
        assert mine.algorithm == theirs.algorithm, generator
        assert dict(mine.parameters) == dict(theirs.parameters), generator
        if generator.startswith("RES"):
            current = generator.split("-")[1]
            assert _resonances(tune, generator, current) == _resonances(other, generator, current)


@pytest.mark.parametrize("probe", [14, -14])
def test_whole_tune_builds(probe):
    model = build_tune(TUNE, probe, C12, strict=False)
    assert model.unsupported == {}
    assert set(model.channels) | set(model.absent) == set(model.tune.generators())
    assert set(model.channels) - {"QEL-CC"} <= set(IDENTICAL)
    total = np.asarray(model.total(energies=np.asarray([1.0, 5.0])))
    assert np.all(np.isfinite(total)) and np.all(total > 0)
    jax.clear_caches()
