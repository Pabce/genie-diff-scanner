"""GEM21_11a_00_000: outgoing-electron spectra of every generator (docs/SPECTRA.md).

QEL-EM and MEC-EM on a nucleus are the SuSAv2 tensor contraction itself.
RES-EM and DIS-EM on a nucleus are the free-nucleon density folded over the
nuclear state of GENIE's event chain (models.inelastic_fold); on a free nucleon
they are the density with its Jacobian, and QEL-EM there is an elastic line
with bin integrals only. References are scanner point densities in
validation/gem21_11a/scanner_spectra.json (nb per GeV per unit cosine).

Run through the memory guard:
    scripts/memguard.py --limit-gb 6 --timeout 900 -- .venv/bin/python -m pytest tests/test_spectra_gem21_11a.py -q -p no:warnings
"""
import dataclasses
import gc
import json
import os
import pathlib
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from genie_diff_scanner.models import dis_join, inelastic_bound, inelastic_fold, nuclear_c12, res_em  # noqa: E402
from genie_diff_scanner.models.tensor_em import GEV2_TO_NB  # noqa: E402
from genie_diff_scanner.observables import inelastic_c12  # noqa: E402
from genie_diff_scanner.tunes import Unsupported, build_channel as _build_channel, build_tune, resolve_tune  # noqa: E402
from genie_diff_scanner.tunes.channels import dis_kno_em  # noqa: E402
from genie_diff_scanner.tunes.resolve import DEFAULT_CONFIG_ROOT  # noqa: E402


def build_channel(*args, **kwargs):
    """The channel in the raw convention: its ``spectrum`` is the plain average over nuclear states, the
    convention of the scanner references and of the identities in this file. GENIE's event convention, which
    ``spectrum`` is for resonance production and DIS on a nucleus (docs/OBSERVABLES.md), has
    tests/test_spectra_event.py."""
    channel = _build_channel(*args, **kwargs)
    if channel is None or channel.spectrum_raw is None:
        return channel
    return dataclasses.replace(channel, spectrum=channel.spectrum_raw, spectrum_raw=None)


ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "validation/gem21_11a/scanner_spectra.json"
TUNE = "GEM21_11a_00_000"
ELECTRON = 11
C12, O16, AR40, FE56 = 1000060120, 1000080160, 1000180400, 1000260560
PROTON, NEUTRON, DEUTERIUM = 1000010010, 1000000010, 1000010020
NUCLEI = (C12, O16, AR40, FE56)
GENERATORS = ("QEL-EM", "MEC-EM", "RES-EM", "DIS-EM")
K2 = (1.159, 0.793353340291)          # W up to 1.5 GeV
K3 = (2.222, 0.963630453209)          # W through Wcut around E' = 1.03 GeV
REMOVAL_C, REMOVAL_AR = "RFG-NucRemovalE@Pdg=1000060120", "RFG-NucRemovalE@Pdg=1000180400"
KF_CA = "FermiMomentumTable/SuSA:kf-p@Pdg=1000200400"

pytestmark = pytest.mark.skipif(not DEFAULT_CONFIG_ROOT.is_dir(), reason="GENIE config tree not available")


@pytest.fixture(scope="module")
def tune():
    return resolve_tune(TUNE)


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE.is_file():
        pytest.skip("scanner reference not available")
    return json.loads(REFERENCE.read_text())


_BUILT = {}
MEMORY_CEILING_GB = 3.0


def _resident_gb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip() or 0) / 1048576.0


@pytest.fixture(scope="module")
def channels(tune):
    def get(generator, target, accuracy=1e-3):
        key = (generator, target, accuracy)
        if key not in _BUILT:
            _BUILT[key] = build_channel(tune, generator, ELECTRON, target, accuracy=accuracy)
        return _BUILT[key]
    yield get
    _BUILT.clear()
    jax.clear_caches()


@pytest.fixture(autouse=True)
def bounded_memory():
    """Drop compiled programs, and the built channels that hold them, whenever
    the process passes the ceiling; the next test rebuilds what it needs."""
    yield
    if _resident_gb() > MEMORY_CEILING_GB:
        _BUILT.clear()
        jax.clear_caches()
        gc.collect()


def _spectrum_nb(channel, energy, eprime, cosine, values=None):
    eprime = np.asarray(eprime)
    return np.asarray(channel.spectrum(dict(channel.parameters) if values is None else values, energy, eprime,
                                       np.full_like(eprime, cosine))) * GEV2_TO_NB


def _tangent(channel, key, energy, eprime, cosine):
    base, eprime = dict(channel.parameters), np.asarray(eprime)
    cosines = np.full_like(eprime, cosine)
    return np.asarray(jax.jvp(lambda x: channel.spectrum({**base, key: x}, energy, eprime, cosines), (float(base[key]),), (1.0,))[1])


def _central(channel, key, energy, eprime, cosine, step):
    base, eprime = dict(channel.parameters), np.asarray(eprime)
    cosines = np.full_like(eprime, cosine)
    return (np.asarray(channel.spectrum({**base, key: base[key] + step}, energy, eprime, cosines)) -
            np.asarray(channel.spectrum({**base, key: base[key] - step}, energy, eprime, cosines))) / (2 * step)


# ---------------------------------------------------------------- check 1: the scanner

@pytest.mark.parametrize("target", NUCLEI)
@pytest.mark.parametrize("generator", ["QEL-EM", "MEC-EM"])
def test_tensor_spectrum_is_the_scanner_point_density(generator, target, channels, reference):
    """GENIE samples the lepton from the tensor contraction: the same number, on every nucleus."""
    channel = channels(generator, target)
    for kinematic in reference[str(target)]["kinematics"].values():
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"], kinematic["cos"])
        scan = np.asarray(kinematic[generator])
        assert np.abs(scan).max() > 0
        assert np.allclose(port, scan, rtol=1e-8, atol=1e-10 * np.abs(scan).max()), (generator, target)


@pytest.mark.parametrize("target", NUCLEI)
def test_folded_resonance_spectrum_matches_the_scanner(target, channels, reference):
    """The scanner averages 524288 nuclear states; that fold is good to a few
    1e-4 of the peak, and relatively worse where the spectrum is small."""
    channel = channels("RES-EM", target)
    for kinematic in reference[str(target)]["kinematics"].values():
        chosen = slice(0, None, 2)
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"])
        scan = np.asarray(kinematic["RES-EM"])[chosen]
        assert np.allclose(port, scan, rtol=3e-3, atol=3e-4 * np.abs(kinematic["RES-EM"]).max()), (target, port / np.maximum(scan, 1e-30) - 1)


@pytest.mark.parametrize("target, kinematic", [(C12, "E1159_th375"), (O16, "E0560_th600"), (AR40, "E2222_th155"),
                                                (FE56, "E1159_th375")])
def test_folded_dis_spectrum_matches_the_scanner(target, kinematic, channels, reference):
    channel = channels("DIS-EM", target)
    entry = reference[str(target)]["kinematics"][kinematic]
    chosen = slice(0, None, 3)
    port = _spectrum_nb(channel, entry["E"], entry["eprime"][chosen], entry["cos"])
    scan = np.asarray(entry["DIS-EM"])[chosen]
    assert np.abs(scan).max() > 0
    assert np.allclose(port, scan, rtol=3e-3, atol=5e-4 * np.abs(entry["DIS-EM"]).max()), (target, port / np.maximum(scan, 1e-30) - 1)


@pytest.mark.parametrize("target", [PROTON, NEUTRON])
@pytest.mark.parametrize("generator", ["RES-EM", "DIS-EM"])
def test_free_nucleon_spectrum_is_the_density_with_its_jacobian(generator, target, channels, reference):
    channel = channels(generator, target)
    for kinematic in reference[str(target)]["kinematics"].values():
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"], kinematic["cos"])
        scan = np.asarray(kinematic[generator])
        assert np.abs(scan).max() > 0
        assert np.allclose(port, scan, rtol=1e-6, atol=1e-9 * np.abs(scan).max()), (generator, target)


def test_spectra_follow_moved_parameters(channels, reference):
    """Every movable XML key of the four channels moved by up to 5% at once: the
    scanner with the moved XML against the spectra at the same values."""
    entry = reference.get("moved|%d" % C12)
    if entry is None:
        pytest.skip("moved-parameter scanner run not available")
    kinematic = next(iter(entry["kinematics"].values()))
    assert (kinematic["E"], kinematic["cos"]) == K2
    nominal = reference[str(C12)]["kinematics"]["E1159_th375"]
    for generator in GENERATORS:
        channel = channels(generator, C12)
        values = {key: entry["parameters"].get(key, value) for key, value in channel.parameters.items()}
        assert sum(values[key] != channel.parameters[key] for key in values) >= 2
        chosen = slice(0, None, 3) if generator == "DIS-EM" else slice(0, None, 1)
        port = _spectrum_nb(channel, kinematic["E"], kinematic["eprime"][chosen], kinematic["cos"], values)
        scan = np.asarray(kinematic[generator])[chosen]
        peak = np.abs(kinematic[generator]).max()
        folded = generator in ("RES-EM", "DIS-EM")
        assert np.allclose(port, scan, rtol=3e-3 if folded else 1e-8, atol=(5e-4 if folded else 1e-10) * peak), generator
        # ... and the move is visible: the nominal spectrum is somewhere else.
        assert np.abs(np.asarray(nominal[generator])[chosen] - scan).max() > 2e-3 * peak, generator


# ---------------------------------------------------------------- the fold itself

def test_general_fold_reproduces_the_carbon_prototype():
    """models.inelastic_fold with carbon's inputs is observables.inelastic_c12
    (the 2026-10-29 prototype, validated against the scanner) to rounding."""
    path = dis_kno_em.dis._pdf_root() / dis_kno_em.PDF_FILE
    if not path.is_file():
        pytest.skip("PDF grid not available")
    grid = dis_kno_em._grid(str(path))
    p = inelastic_c12.Parameters()
    c = p.common
    prototype_rule, rule = inelastic_c12.rules(2, 6, 6), inelastic_fold.rules(2, 6, 6)
    species = [inelastic_fold.local_fgm_species(12, 6, neutron, p.nuclear.target_mass, p.nuclear.remnant_masses[int(neutron)],
                                                r0=p.nuclear.r0) for neutron in (False, True)]
    weights, atom = nuclear_c12.momentum_weights(p.nuclear)
    for one in species:
        assert np.allclose(one.weights, weights, rtol=1e-12, atol=0.0) and float(one.atom) == pytest.approx(float(atom), rel=1e-12)

    def general(energy, eprime, cosine):
        norms = res_em.normalizations(p.res, c, prototype_rule.normalization)
        lab = inelastic_fold.Lab(energy, eprime, cosine, c.electron_mass, c.electron_mass)
        total = jnp.zeros(2)
        for neutron, one in zip((False, True), species):
            join = dis_join.build(p.dis, c, neutron)
            kernel = inelastic_fold.Kernel(
                densities=(lambda er, m, w, q2, neutron=neutron: jnp.sum(res_em.raw_channels(p.res, c, er, w, q2, neutron, norms)),
                           lambda er, m, w, q2, neutron=neutron, join=join: inelastic_bound.dis_raw(
                               grid, p.dis, c, p.nuclear_dis, er, m, w, q2, neutron, join)),
                minimum_energy=lambda m, w, q2, neutron=neutron: jnp.stack(
                    [inelastic_bound.minimum_energy(c, m, w, q2, neutron, False), inelastic_bound.minimum_energy(c, m, w, q2, neutron, True)]),
                boundaries=lambda q2, neutron=neutron, join=join: inelastic_c12._boundary_coefficients(grid, p, q2, neutron, join),
                w_floor=c.neutron_mass + 2e-6, q2_floor=c.q2_min)
            total = total + inelastic_fold.spectrum(one, lab, kernel, rule)
        return total

    point = (2.222, 1.1, 0.9)
    ours = np.asarray(jax.jit(general)(*point))
    theirs = np.asarray(jax.jit(lambda e, ep, cs: inelastic_c12.integral(grid, p, e, ep, cs, prototype_rule, "scanner_cached"))(*point))
    assert np.all(theirs > 1000.0)
    assert np.allclose(ours, theirs, rtol=1e-10, atol=0.0), ours / theirs - 1


def test_nuclear_species_follow_genie(tune):
    """Masses from GENIE's ion table, densities and histogram from LocalFGM; a
    nucleus above A = 20 has the Woods-Saxon density and no p = 0 atom to speak of."""
    from genie_diff_scanner.tunes.channels import fold_local_fgm
    carbon, _ = fold_local_fgm.species(tune, "RES-EM", C12)
    iron, notes = fold_local_fgm.species(tune, "DIS-EM", FE56)
    assert (float(carbon[False].target_mass), float(carbon[False].remnant_mass), float(carbon[True].remnant_mass)) == (
        11.1748631, 10.2525479, 10.2540193)
    assert (float(iron[False].count), float(iron[True].count)) == (26.0, 30.0)
    assert float(iron[False].remnant_mass) == 51.1616885 and float(iron[True].remnant_mass) == 51.1614086      # Mn55, Fe55
    for one in list(carbon.values()) + list(iron.values()):
        assert float(jnp.sum(one.weights) + one.atom) == pytest.approx(1.0, abs=1e-9)
        assert 0.2 < float(one.top) < 0.3
    assert float(iron[True].top) > float(iron[False].top)          # more neutrons, larger local Fermi momentum
    assert any("raw average" in note for note in notes)
    with pytest.raises(Unsupported, match="A = 4"):
        fold_local_fgm.species(tune, "RES-EM", DEUTERIUM)


# ---------------------------------------------------------------- check 2: integrals

@pytest.mark.parametrize("generator, target", [("QEL-EM", C12), ("QEL-EM", AR40), ("MEC-EM", FE56)])
def test_plane_integral_of_the_tensor_spectrum_is_the_total(generator, target, channels):
    """The same physics integrated in another order: dE' dQ2 / (2 k k') with Q2
    from the floor, E' panels on quarter rows of the shifted tensor."""
    channel = channels(generator, target)
    pars, energy, me = channel.parameters, 0.56, 0.0005109989461
    carbon = pars.get(REMOVAL_C, 0.0)
    own = next((v for k, v in pars.items() if k.startswith("RFG-NucRemovalE@Pdg=") and k != REMOVAL_C), carbon)
    shift = own - carbon if generator == "QEL-EM" else 2 * (own - carbon) - 2 * carbon
    x, w = np.polynomial.legendre.leggauss(4)
    x, w = (x + 1) / 2, w / 2
    edges = np.sort(np.concatenate(([me + 1e-9, energy - 1e-9], np.arange(min(energy - 1e-9, energy - shift), me, -0.00125))))
    ep = (edges[:-1, None] + np.diff(edges)[:, None] * x).ravel()
    wep = (np.diff(edges)[:, None] * w).ravel()
    k, kp = np.sqrt(energy**2 - me**2), np.sqrt(ep**2 - me**2)
    low = np.maximum(pars["EM-Q2-min"], 2 * energy * ep - 2 * k * kp - 2 * me**2)
    high = 2 * energy * ep + 2 * k * kp - 2 * me**2
    is_open = high > low
    a, b = np.log(np.where(is_open, low, 1.0)), np.log(np.where(is_open, high, 2.0))
    t_edges = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, 13)
    q2 = np.exp((t_edges[:, :-1, None] + np.diff(t_edges, axis=1)[:, :, None] * x).reshape(len(ep), -1))
    wq = (np.diff(t_edges, axis=1)[:, :, None] * w).reshape(len(ep), -1)
    cosine = np.clip((2 * energy * ep[:, None] - 2 * me**2 - q2) / (2 * k * kp[:, None]), -1.0, 1.0)
    weight = np.where(is_open[:, None], wep[:, None] * wq * q2 / (2 * k * kp[:, None]), 0.0)
    density = np.asarray(channel.spectrum(dict(pars), energy, np.broadcast_to(ep[:, None], cosine.shape), cosine))
    total = float(np.sum(weight * density))
    assert total == pytest.approx(float(channel.sigma(dict(pars), np.asarray([energy]))[0]), rel=1e-3)


def test_fold_rule_is_converged(channels):
    energy, cosine = K3
    eprime = [0.9537, 1.0337, 1.3137]
    for generator in ("RES-EM", "DIS-EM"):
        coarse = _spectrum_nb(channels(generator, AR40), energy, eprime, cosine)
        fine = _spectrum_nb(channels(generator, AR40, 1e-4), energy, eprime, cosine)
        assert np.all(fine > 0)
        assert np.allclose(coarse, fine, rtol=1e-4, atol=0.0), (generator, coarse / fine - 1)


def test_elastic_line_on_a_free_nucleon_has_bins_only(tune, channels):
    channel = channels("QEL-EM", PROTON)
    assert channel.spectrum is None and channel.spectrum_bins is not None
    pars, energy = dict(channel.parameters), 1.159
    sigma = float(channel.sigma(pars, np.asarray([energy]))[0])
    whole = np.asarray(channel.spectrum_bins(pars, energy, np.asarray([0.0, energy]), np.asarray([-1.0, 1.0])))
    assert whole.shape == (1, 1) and float(whole[0, 0]) == pytest.approx(sigma, rel=1e-6)
    e_edges, c_edges = np.linspace(0.0, energy, 24), np.linspace(-1.0, 1.0, 9)
    bins = np.asarray(channel.spectrum_bins(pars, energy, e_edges, c_edges))
    assert bins.shape == (23, 8) and np.all(bins >= 0)
    assert float(bins.sum()) == pytest.approx(sigma, rel=1e-4)
    # The line E'(cos) crosses each cos bin once: at most a few E' bins are lit per column.
    assert np.all((bins > 0).sum(axis=0) <= 8) and (bins > 0).sum() >= 8
    model = build_tune(tune, ELECTRON, PROTON, strict=False)
    with pytest.raises(Unsupported, match="spectrum_bins"):
        model.spectrum(energy=energy, eprime=[0.9], cosine=[0.8], convention="raw")
    summed = model.spectrum_bins(energy=energy, eprime_edges=[0.6, 0.8, 1.0], cosine_edges=[0.7, 0.9], convention="raw")
    assert set(summed) == {"QEL-EM", "RES-EM", "DIS-EM"} and all(np.all(np.isfinite(v)) for v in summed.values())


# ---------------------------------------------------------------- check 3: derivatives

@pytest.mark.parametrize("generator, target, kinematic, eprime, keys", [
    ("QEL-EM", AR40, K2, (0.8537, 0.9337, 1.0137), ("QEL-EM-XSecScale", REMOVAL_AR, REMOVAL_C, KF_CA)),
    ("MEC-EM", AR40, K2, (0.6137, 0.7737, 0.9337), ("MEC-EM-XSecScale", REMOVAL_AR, KF_CA)),
    ("MEC-EM", C12, K2, (0.6137, 0.7737, 0.9337), (REMOVAL_C,)),
    ("RES-EM", C12, K2, (0.5137, 0.6537, 0.7937), ("RES-EM-XSecScale", "RES-Mv", "RES-Omega")),
    ("RES-EM", O16, K3, (0.9537, 1.0337, 1.1137), ("Wcut",)),
    ("DIS-EM", C12, K3, (0.9537, 1.0337), ("Wcut", "BY-A", "NRB-EM-XSecScale")),
    ("DIS-EM", PROTON, K2, (0.3737, 0.5137), ("BY-A", "DIS-HMultWgt-vp-EM-m2")),
])
def test_spectrum_derivative_matches_finite_differences(generator, target, kinematic, eprime, keys, channels):
    channel = channels(generator, target)
    for key in keys:
        assert key in channel.differentiable
        tangent = _tangent(channel, key, kinematic[0], eprime, kinematic[1])
        finite = _central(channel, key, kinematic[0], eprime, kinematic[1], 1e-4 * abs(channel.parameters[key]))
        scale = max(np.abs(tangent).max(), np.abs(finite).max())
        assert scale > 0, key
        assert np.allclose(tangent, finite, atol=1e-4 * scale), (key, tangent, finite)


def test_wcut_derivative_at_the_poles_of_the_1700_resonances(channels):
    """Two resonances have their pole at Wcut = 1.7 GeV. A quadrature edge at
    the pole on top of the moving cut used to lose part of d/dWcut exactly
    there: three steps against autodiff."""
    channel = channels("RES-EM", C12)
    assert channel.parameters["Wcut"] == 1.7
    tangent = _tangent(channel, "Wcut", K3[0], [1.0337, 1.1137], K3[1])
    for step in (1e-5, 3e-5, 1e-4):
        finite = _central(channel, "Wcut", K3[0], [1.0337, 1.1137], K3[1], step)
        assert np.allclose(tangent, finite, rtol=1e-4), (step, tangent, finite)


# ---------------------------------------------------------------- the interface

def test_spectrum_is_zero_outside_the_lepton_plane(channels):
    for generator in GENERATORS:
        channel = channels(generator, C12)
        values = np.asarray(channel.spectrum(dict(channel.parameters), 1.159, np.asarray([1.3, 1.159, 0.0003, 0.9]),
                                             np.asarray([0.9, 0.9, 0.9, 1.5])))
        assert np.all(values == 0.0), generator
        shaped = np.asarray(channel.spectrum(dict(channel.parameters), 1.159, np.full((2, 3), 0.9), np.full((2, 3), 0.8)))
        assert shaped.shape == (2, 3) and np.all(np.isfinite(shaped)) and np.all(shaped == shaped[0, 0])


def test_whole_tune_spectrum(tune):
    model = build_tune(tune, ELECTRON, C12, strict=False)
    energy, cosine = K2
    eprime = np.asarray([0.5137, 0.7137, 0.9337])
    parts = model.spectrum(energy=energy, eprime=eprime, cosine=np.full(3, cosine), convention="raw")
    assert set(parts) == set(GENERATORS)
    total = sum(np.asarray(v) for v in parts.values())
    assert np.all(np.isfinite(total)) and np.all(total > 0)
    assert np.argmax(np.asarray(parts["QEL-EM"])) == 2 and np.asarray(parts["DIS-EM"])[0] > np.asarray(parts["DIS-EM"])[2]
    # Wcut reaches RES and DIS and nothing else; the scale of one channel is that channel.
    tangent = np.asarray(model.spectrum_jvp({"MEC-EM-XSecScale": 1.0}, energy=energy, eprime=eprime, cosine=np.full(3, cosine), convention="raw"))
    assert np.allclose(tangent, np.asarray(parts["MEC-EM"]), rtol=1e-12)
    bins = model.spectrum_bins(energy=energy, eprime_edges=[0.85, 0.95], cosine_edges=[0.75, 0.80], order=4, convention="raw")
    assert all(np.asarray(v).shape == (1, 1) for v in bins.values()) and float(bins["QEL-EM"][0, 0]) > 0
    del model
    jax.clear_caches()
    gc.collect()
