"""Two-particle-two-hole (MEC) channels of a tune.

MEC-CC  genie::NievesSimoVacasMECPXSec2016
        Valencia hadron-tensor tables contracted with the lepton tensor and
        integrated over the lepton rectangle of genie::MECXSec.
MEC-NC  genie::EmpiricalMECPXSec2015
        A fixed fraction of the nuclear NC elastic cross section (Ahrens with
        the local-Fermi-gas suppression), summed over nn, pn and pp clusters.

The empirical model for MEC-CC (G18_02a) and genie::SuSAv2MECPXSec (G21, G24)
are not built here.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp

from ...assets.tensors import read_tensor
from ...core.contracts import Target
from ...models import free_weak, mec_empirical, mec_empirical_nc, mec_nieves, mec_nieves_integrals, mec_tensor_totals
from ...numerics.moving_boundary import gauss_legendre
from ..api import Channel, Unsupported
from ..resolve import split_algorithm

NIEVES = "genie::NievesSimoVacasMECPXSec2016"
EMPIRICAL = "genie::EmpiricalMECPXSec2015"

# GENIE's kLightSpeed*kPlankConstant/fermi, which turns the density into a Fermi momentum.
HBARC = 0.1973269804
CLUSTERS = ("nn", "pn", "pp")


def _genie_data():
    return Path(os.environ.get("DIFF_XSEC_GENIE_DATA", "/Users/pbarham/opt/genie-dev/data"))


def _public_key(tune, owner, key, value):
    """The XML key, prefixed by its owner if CommonParam.xml holds another value for it."""
    sets = tune.sets("CommonParam.xml")
    holders = [sets.get("Tunable", {})] + list(sets.values())
    common = next((values[key] for values in holders if key in values), value)
    return key if common == value else f"{owner}:{key}"


@lru_cache(maxsize=None)
def _ion_masses(path):
    masses = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) > 7 and fields[5] == "Ion":
            masses[int(fields[2])] = float(fields[7])
    return masses


@lru_cache(maxsize=None)
def _tensor(path):
    return read_tensor(path).tensor


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator not in ("MEC-CC", "MEC-NC"):
        raise Unsupported(f"{generator} is not a MEC generator")
    a, z = (target // 10) % 1000, (target // 10000) % 1000
    # MECInteractionListGenerator makes nothing below A = 4, and only neutrinos
    # have weak MEC interactions.
    if abs(probe) not in (12, 14, 16) or target < 1000000000 or a < 4:
        return None
    algorithm, config = tune.model(generator)
    if algorithm == EMPIRICAL and (generator == "MEC-CC" or tune.nuclear_model()[0] != "genie::LocalFGM"):
        from . import mec_empirical as empirical_channel       # scales the tune's own QE totals
        return empirical_channel.build(tune, generator, probe, target, accuracy=accuracy)
    if generator == "MEC-CC" and algorithm == "genie::SuSAv2MECPXSec":
        from . import mec_susav2
        return mec_susav2.build(tune, generator, probe, target, accuracy=accuracy)
    if generator == "MEC-CC" and algorithm == NIEVES:
        return _nieves_cc(tune, config, probe, target, a, z, accuracy)
    if generator == "MEC-NC" and algorithm == EMPIRICAL:
        return _empirical_nc(tune, config, probe, target, a, z, accuracy)
    raise Unsupported(f"{generator} model {algorithm}/{config} is not built by diff_xsec.tunes.channels.mec")


def _nieves_cc(tune, config, probe, target, a, z, accuracy):
    settings = tune.algorithm(NIEVES, config)
    for key in ("MECScaleAlg", "QvalueShifterAlg"):
        if key in settings:
            raise Unsupported(f"{NIEVES}/{config} sets {key} = {settings[key]}; "
                              "only the unscaled, unshifted Valencia total is built")
    integrator, integrator_config = split_algorithm(settings["NumericalIntegrationAlg"])
    tables_name, tables_config = split_algorithm(settings["HadronTensorAlg"])
    if integrator != "genie::MECXSec" or tables_name != "genie::NievesMECHadronTensorModel":
        raise Unsupported(f"{NIEVES}/{config} uses {integrator} and {tables_name}")
    lister = tune.algorithm(tune.algorithm("genie::EventGenerator", "MEC-CC")["ILstGen"])
    if lister["SetDiNucleonCode"]:
        raise Unsupported("MECInteractionListGenerator sets dinucleon codes, which is the empirical-model "
                          "layout; the Valencia total is built for the inclusive interaction only")

    # GENIE has tensors for a few isoscalar nuclei and rescales the nearest one
    # by pair counts for the others; it returns zero where it has no substitute.
    tables = tune.algorithm(tables_name, tables_config)
    prefix = "MEC_FullAll@Pdg="
    available = sorted(int(key[len(prefix):]) for key in tables if key.startswith(prefix))
    nucleus = mec_nieves.Target(a, z)
    tensor_target = mec_nieves.resolve_tensor_target(nucleus, available)
    if tensor_target is None:
        return None
    folder = Path(tables["DataPath"])
    if tables.get("DataPathType", "relative") != "absolute":       # relative to $GENIE
        folder = _genie_data().joinpath(*folder.parts[1:]) if folder.parts[0] == "data" else _genie_data().parent / folder
    full, pairs = (_tensor(str(folder / tables[f"MEC_{kind}@Pdg={tensor_target}"])) for kind in ("FullAll", "Fullpn"))
    bundle = mec_nieves.TensorBundle(full, full, pairs)

    # The energy that does not reach the nucleons is the mass difference to
    # the final nucleus (Z+1 for neutrinos, Z-1 for antineutrinos) in GENIE's
    # own table of nuclear masses. GENIE aborts if that nucleus is not listed.
    masses = _ion_masses(str(_genie_data() / "evgen/catalogues/pdg/genie_pdg_table.txt"))
    final = target + (10000 if probe > 0 else -10000)
    if final not in masses or target not in masses:
        raise Unsupported(f"GENIE's nuclear mass table has no entry for {target} or {final}, so the Valencia Q value is undefined")
    q_value = masses[final] - masses[target]

    # GENIE integrates the signed contraction (it can be slightly negative for
    # antineutrinos and for rescaled targets), so the sign is kept here too.
    profile = mec_nieves.Profile(nucleus, probe, tensor_target, q_value, current="CC", signed_response=True)
    lepton_mass = profile.final_mass
    q3max = tune.algorithm(integrator, integrator_config)["NSV-Q3Max"]
    scale = settings[profile.scale_key]
    scale_name = _public_key(tune, f"{NIEVES}/{config}", profile.scale_key, scale)
    q3max_name = _public_key(tune, f"{integrator}/{integrator_config}", "NSV-Q3Max", q3max)

    # The integrand is piecewise bilinear between tensor knots and every knot
    # crossing is a panel edge, so few nodes per panel are enough: 4 nodes are
    # within 2e-5 of 8 nodes at all energies (2 nodes within 3e-4, but their
    # dependence on NSV-Q3Max is not converged).
    rule = gauss_legendre(4 if accuracy >= 1e-3 else 8)

    @jax.jit
    def total(scale, q3max, energy):
        controls = {profile.scale_key: scale, "NSV-Q3Max": q3max}
        return mec_nieves_integrals.native_total(bundle, profile, controls, energy, rule,
                                                 threshold_energy=lepton_mass).values[0]

    def sigma(parameters, energies):
        scale, q3max = (jnp.asarray(parameters[name], dtype=jnp.float64) for name in (scale_name, q3max_name))
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        return jnp.stack([total(scale, q3max, energy) for energy in energies]) if energies.size else energies

    notes = (
        f"Tensor tables of {tensor_target}" + ("" if tensor_target == target else f", rescaled by pair counts to {target}")
        + f"; Q value {q_value:.6f} GeV from GENIE's nuclear mass table.",
        "GENIE integrates this with VEGAS at relative tolerance 5e-4; here a fixed Gauss-Legendre rule on the "
        "panels between tensor knots.",
        "NSV-Q3Max is a live input but not listed as differentiable. The tables end at q3 = 1.2 GeV. Above that "
        "value the cross section does not depend on it; below, the cut removes phase space starting as "
        "(1.2 - Q3Max)^(3/2). At the usual tune value 1.2 the derivative is therefore zero, but finite differences "
        "only approach it as sqrt(step), and autodiff evaluates a square root at zero there. Away from 1.2 "
        "autodiff agrees with finite differences.",
        "Spectrum: the tensor contraction itself, d2sigma/dT dcos at T = E' - m, zero outside the lepton rectangle; "
        "GENIE samples the lepton from it before anything else.",
    )

    # Lepton spectrum (docs/SPECTRA.md): the point density the total integrates.
    @jax.jit
    def points(scale, q3max, energy, eprime, cosine):
        box = mec_tensor_totals.domain(energy, lepton_mass, q3max)

        def one(x):
            inside = ((x[0] > lepton_mass) & (x[0] < energy) & (jnp.abs(x[1]) <= 1) & box.supported
                      & (energy - x[0] <= box.q0_upper) & (x[1] >= box.cosine_lower))
            kinetic = jnp.where(inside, x[0] - lepton_mass, 0.5 * (energy - lepton_mass))
            value = mec_nieves.differential(bundle, profile, {profile.scale_key: scale}, energy, kinetic,
                                            jnp.where(inside, x[1], 1.0)).values[0]
            return jnp.where(inside, value, 0.0)

        return jax.lax.map(one, (eprime, cosine), batch_size=8)

    def spectrum(parameters, energy, eprime, cosine):
        scale, q3max = (jnp.asarray(parameters[name], dtype=jnp.float64) for name in (scale_name, q3max_name))
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(scale, q3max, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    return Channel("MEC-CC", probe, target, f"{NIEVES}/{config}", {scale_name: scale, q3max_name: q3max},
                   sigma, differentiable=(scale_name,), notes=notes, spectrum=spectrum)


def _empirical_nc(tune, config, probe, target, a, z, accuracy):
    settings = tune.algorithm(EMPIRICAL, config)
    if settings.get("IntegrateForReweighting", False):
        raise Unsupported(f"{EMPIRICAL}/{config} integrates its W,Q2 shape directly (IntegrateForReweighting)")
    elastic, elastic_config = tune.model("QEL-NC")
    if elastic != "genie::AhrensNCELPXSec":
        raise Unsupported(f"{EMPIRICAL} scales the NC elastic model {elastic}; only Ahrens is built")
    ahrens_settings = tune.algorithm(elastic, elastic_config)
    integrator = split_algorithm(ahrens_settings["XSec-Integrator"])[0]
    nuclear_model = tune.nuclear_model()[0]
    if integrator != "genie::QELXSec" or nuclear_model != "genie::LocalFGM":
        raise Unsupported(f"{EMPIRICAL} for MEC-NC is built for Ahrens integrated by genie::QELXSec with the "
                          f"genie::LocalFGM suppression, not {integrator} with {nuclear_model}")

    ahrens_keys = tuple(free_weak.AHRENS_KEYS)
    rate_keys = tuple(sorted(mec_empirical.rate_keys("NC")))
    shape_keys = tuple(sorted(mec_empirical.SHAPE_KEYS))
    names, nominal = {}, {}
    for owner, source, keys in ((f"{elastic}/{elastic_config}", ahrens_settings, ahrens_keys),
                                (f"{EMPIRICAL}/{config}", settings, rate_keys + shape_keys)):
        for key in keys:
            names[key] = _public_key(tune, owner, key, source[key])
            nominal[names[key]] = source[key]

    nucleus = Target(target, a, z)
    # Panels are split at the Fermi-suppression joins and the dipole scales:
    # 6 nodes per panel are within 1e-4 of 36 nodes from 0.1 to 100 GeV.
    rule = gauss_legendre(6 if accuracy >= 1e-3 else 12)

    @jax.jit
    def total(ahrens, rates, energy):
        # GENIE builds a fresh elastic interaction for each nucleon species, so
        # the struck nucleon sits at radius zero and the suppression uses the
        # central density.
        proton, neutron = (
            mec_empirical_nc.ahrens_local_total(ahrens, energy, rule, target=nucleus, probe_pdg=probe, hit_pdg=hit,
                                                radius=0.0, mass=mass, hbarc=HBARC).value
            for hit, mass in ((2212, free_weak.PROTON_MASS), (2112, free_weak.NEUTRON_MASS)))
        return sum(mec_empirical.combine_selected_qe(rates, target=nucleus, probe=probe, current="NC", cluster=cluster,
                                                     proton_total=proton, neutron_total=neutron).value
                   for cluster in CLUSTERS)

    def sigma(parameters, energies):
        ahrens = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in ahrens_keys}
        rates = {key: jnp.asarray(parameters[names[key]], dtype=jnp.float64) for key in rate_keys}
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        return jnp.stack([total(ahrens, rates, energy) for energy in energies]) if energies.size else energies

    notes = (
        f"Normalised to {elastic}/{elastic_config} integrated over Q2 with the local-Fermi-gas suppression at the "
        "nuclear centre: (Z sigma_p + N sigma_n)/A times EmpiricalMEC-FracNCQE times (A/12)^(APower-1) for A >= 12.",
        "EmpiricalMEC-FracPN_NC splits the rate between clusters and cancels in their sum; EmpiricalMEC-Mq2d, -Mass "
        "and -Width shape only the W,Q2 distribution. The total does not depend on these four, so their derivative "
        "is exactly zero.",
    )
    from . import mec_empirical_fold
    channel = Channel("MEC-NC", probe, target, f"{EMPIRICAL}/{config}", nominal, sigma,
                      differentiable=tuple(nominal), notes=notes)
    return mec_empirical_fold.attach(channel, tune, "MEC-NC", probe, target, names=names, rate_keys=rate_keys,
                                     accuracy=accuracy)
