"""QEL-CC with genie::HybridXSecAlgorithm and its SuSAv2 child (G21_11a).

The hybrid algorithm is a routing table. Its XML lists interactions, written
as GENIE prints them, that go to a named cross-section algorithm, and a default
algorithm for every other interaction. In G21_11a the listed interactions are
the charged-current ones on a free nucleon, sent to Llewellyn-Smith; nuclei
fall to the default, genie::SuSAv2QELPXSec. The table is read from the tune.

SuSAv2QELPXSec (Model-Config 1) has one quasi-elastic hadron tensor, for
carbon, per struck nucleon, tabulated in energy and momentum transfer. The
same table serves neutrinos and antineutrinos; only the sign of the
vector-axial interference changes. Its contraction with the lepton tensor is
integrated over the lepton rectangle of genie::MECXSec (see mec_susav2). Other
nuclei reuse the carbon tensor: the cross section is multiplied by the number
of struck nucleons and by kF_carbon/kF with proton Fermi momenta from the
tune's table (the row closest in Z when the nucleus has none), and the energy
transfer is shifted by the difference of removal energies between the nucleus
(by mass-number class) and carbon.

QEL-EM (GEM21_11a) goes through the same hybrid table for electrons. Nuclei
fall to SuSAv2QELPXSec with two electromagnetic carbon tensors, one per struck
nucleon species, each weighted by Z/2 or N/2; the Q2 floor is the tune's
EM-Q2-min. A free proton or neutron is listed for genie::RosenbluthPXSec,
whose total is the integral of d sigma/d Q2 over GENIE's Q2 range.

Lepton spectra (docs/SPECTRA.md) for electrons: on a nucleus GENIE samples the
lepton from the tensor contraction, so the spectrum is that point density,
inside the lepton rectangle of the total. On a free nucleon elastic scattering
is a line in (E', cos): only bin integrals are defined.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from ...models import elastic_form_factors, free_elastic, free_weak, nuclear_general, qel_susav2_general
from ...models import qel_tensor_totals
from ...numerics.moving_boundary import gauss_legendre
from ..api import Channel, Unsupported
from ..resolve import split_algorithm
from . import qe
from .mec_susav2 import CARBON, carbon_scaling, public_key, tensor_path, tensor_table
from .qe_ahrens_fermi_gas import fermi_momentum

HYBRID = "genie::HybridXSecAlgorithm"
SUSAV2_QEL = "genie::SuSAv2QELPXSec"
LLEWELLYN_SMITH = "genie::LwlynSmithQELCCPXSec"
ROSENBLUTH = "genie::RosenbluthPXSec"
ELECTRON_MASS = 0.0005109989461
ALPHA = 1 / 137.03599976                 # GENIE's compiled kAem
# Table key in SuSAv2QELHadronTensorModel.xml of the electromagnetic tensor of each struck nucleon.
EM_TABLES = {2212: "QE_EM_proton", 2112: "QE_EM_neutron"}


class _Routed:
    """A tune as the algorithm the hybrid selected sees it: the same XML, with
    that algorithm as the QEL-CC model."""

    def __init__(self, tune, child):
        self._tune, self._child = tune, child

    def model(self, generator):
        return self._child if generator == "QEL-CC" else self._tune.model(generator)

    def __getattr__(self, name):
        return getattr(self._tune, name)


def route(tune, probe, target, generator="QEL-CC", hit=None):
    """(owner, child algorithm or None, True if the interaction is listed).

    The key is Interaction::AsString() of charged-current quasi-elastic
    scattering on the nucleon that can take the charge, or of electromagnetic
    scattering on the struck nucleon ``hit`` for QEL-EM.
    """
    algorithm, config = tune.model(generator)
    settings = tune.algorithm(algorithm, config)
    if hit is None:
        hit = 2112 if probe > 0 else 2212
    process = "EM" if generator == "QEL-EM" else "Weak[CC]"
    key = f"XSecAlg@Interaction=nu:{probe};tgt:{target};N:{hit};proc:{process},QES;"
    return f"{algorithm}/{config}", settings.get(key, settings.get("DefaultXSecAlg")), key in settings


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator == "QEL-EM":
        return _build_em(tune, probe, target, accuracy)
    if generator != "QEL-CC":
        raise Unsupported(f"{generator} is not built by tunes.channels.qe_susav2")
    a, z = qe._ion(target)
    neutrino = probe > 0
    # CC QE needs a neutrino on a neutron or an antineutrino on a proton.
    if abs(probe) not in qe.NEUTRINOS or (a - z if neutrino else z) == 0:
        return None
    if tune.model("QEL-CC")[0] != HYBRID:
        raise Unsupported(f"QEL-CC model {'/'.join(tune.model('QEL-CC'))} is not the hybrid algorithm")
    owner, child, listed = route(tune, probe, target)
    if child is None:
        return None                      # no listed route and no default: GENIE's hybrid returns zero
    child_algorithm, child_config = split_algorithm(child)
    how = (f"{owner} lists this interaction for {child}." if listed else
           f"{owner} does not list this interaction; its default is {child}.")

    if child_algorithm == SUSAV2_QEL:
        if a < 2:
            return None                  # SuSAv2QELPXSec is valid for nuclei only
        channel = _susav2(tune, child_config, probe, target, a, z, accuracy)
    elif child_algorithm == LLEWELLYN_SMITH:
        # The hybrid hands the total to the child's own integral, so this is
        # the Llewellyn-Smith channel of a tune that selects it directly.
        from . import qe_llewellyn_smith
        channel = qe_llewellyn_smith.build(_Routed(tune, (child_algorithm, child_config)), generator, probe, target,
                                           accuracy=accuracy)
    else:
        raise Unsupported(f"{owner} sends QEL-CC of {probe} on {target} to {child}, a routing that is not built")
    if channel is None:
        return None
    return dataclasses.replace(channel, algorithm=f"{owner} -> {child}", notes=(how,) + tuple(channel.notes))


def _build_em(tune, probe, target, accuracy):
    """QEL-EM through the hybrid table: SuSAv2 on nuclei, Rosenbluth on a free nucleon."""
    a, z = qe._ion(target)
    if abs(probe) in qe.NEUTRINOS:
        return None                      # the electromagnetic list is for charged leptons
    if probe != 11:
        raise Unsupported(f"QEL-EM for probe {probe}: only electrons are built")
    if tune.model("QEL-EM")[0] != HYBRID:
        raise Unsupported(f"QEL-EM model {'/'.join(tune.model('QEL-EM'))} is not the hybrid algorithm")
    hits = tuple(hit for hit, count in ((2212, z), (2112, a - z)) if count)
    routes = [route(tune, probe, target, "QEL-EM", hit) for hit in hits]
    if len({child for _, child, _ in routes}) != 1:
        raise Unsupported(f"{routes[0][0]} sends protons and neutrons of {target} to different algorithms")
    owner, child, listed = routes[0]
    if child is None:
        return None
    child_algorithm, child_config = split_algorithm(child)
    how = (f"{owner} lists this interaction for {child}." if listed else
           f"{owner} does not list this interaction; its default is {child}.")
    if child_algorithm == SUSAV2_QEL:
        if a < 2:
            return None                  # SuSAv2QELPXSec is valid for nuclei only
        channel = _susav2(tune, child_config, probe, target, a, z, accuracy, generator="QEL-EM")
    elif child_algorithm == ROSENBLUTH:
        if a != 1:
            raise Unsupported(f"{owner} sends QEL-EM on {target} to {child}; Rosenbluth scattering is built for a "
                              "free nucleon only (in a nucleus GENIE folds it with the nuclear model)")
        channel = _rosenbluth(tune, child_config, probe, target, hits[0], accuracy)
    else:
        raise Unsupported(f"{owner} sends QEL-EM of {probe} on {target} to {child}, a routing that is not built")
    return dataclasses.replace(channel, algorithm=f"{owner} -> {child}", notes=(how,) + tuple(channel.notes))


def _susav2(tune, config, probe, target, a, z, accuracy, generator="QEL-CC"):
    em = generator == "QEL-EM"
    owner = f"{SUSAV2_QEL}/{config}"
    settings = tune.algorithm(SUSAV2_QEL, config)
    if settings.get("Model-Config") != 1:
        raise Unsupported(f"{owner} has Model-Config = {settings.get('Model-Config')}; only 1 (the SuSAv2 carbon "
                          "tensor, without the CRPA, Hartree-Fock or blended tables) is built")
    if "QvalueShifterAlg" in settings:
        raise Unsupported(f"{owner} sets QvalueShifterAlg = {settings['QvalueShifterAlg']}; only the unshifted total is built")
    integrator, integrator_config = split_algorithm(settings["XSec-Integrator"])
    tables_algorithm = settings["HadronTensorAlg"]
    if integrator != "genie::MECXSec" or split_algorithm(tables_algorithm)[0] != "genie::SuSAv2QELHadronTensorModel":
        raise Unsupported(f"{owner} uses {integrator} and {tables_algorithm}")

    neutrino = probe > 0
    # (struck nucleon, recoiling nucleon, table key in the XML, kind written in the file)
    if em:
        species = [(hit, hit, EM_TABLES[hit], "QE_EM") for hit, count in ((2212, z), (2112, a - z)) if count]
    else:
        species = [(2112, 2212, "QE_Full", "QE_Full") if neutrino else (2212, 2112, "QE_Full", "QE_Full")]

    nominal, internal, fixed, row = carbon_scaling(tune, owner, settings, a, z,
                                                   qel_susav2_general.removal_key, qel_susav2_general.kf_key)
    table_name = settings["FermiMomentumTable"]
    reference_row = fermi_momentum(tune, table_name, 12, 6, False)[2]

    # Every tensor knot and every crossing of a knot by the kinematic limits is
    # a panel edge, and the tensor is bilinear in between: 2 nodes per panel
    # are within 1e-8 of 4.
    rule = gauss_legendre(2 if accuracy >= 1e-3 else 4)
    pieces, files, padded = [], [], 0
    for hit, recoil, table_key, kind in species:
        path = tensor_path(tune, tables_algorithm, table_key)
        # The two electromagnetic files announce 401 rows in q0 and hold 400; GENIE's reader
        # leaves the last row at zero, which is what this reading policy does.
        tensor, tensor_a, tensor_z, found, _ = tensor_table(str(path), "g21_verified_zero_tail" if em else "strict")
        if (tensor_a, tensor_z, found) != (12, 6, kind):
            raise Unsupported(f"{path.name} is not the carbon quasi-elastic tensor {table_key}")
        profile = qel_susav2_general.Profile(nuclear_general.Target(a, z, hit == 2112), probe, hit, table_name,
                                             row, reference_row)
        masses = dict(incident_mass=ELECTRON_MASS if em else 0.0,
                      final_mass=ELECTRON_MASS if em else free_weak.LEPTON_MASSES[abs(probe)],
                      hit_mass=qe.NUCLEON_MASS[hit], recoil_mass=qe.NUCLEON_MASS[recoil])
        pieces.append((tensor, profile, masses))
        files.append(path.name)
    profile = pieces[0][1]

    scale = float(settings[profile.scale_key])
    internal[profile.scale_key] = public_key(tune, owner, profile.scale_key, scale)
    nominal[internal[profile.scale_key]] = scale
    if em:
        # KPhaseSpace::GetQ2MinEM: the floor comes from the Kinematics list of CommonParam.xml.
        internal["EM-Q2-min"] = "EM-Q2-min"
        nominal["EM-Q2-min"] = float(tune.common("Kinematics")["EM-Q2-min"])
    else:
        # The tensor contraction reads Vud from the global CKM list, not from this algorithm.
        internal["CKM-Vud"] = "CKM-Vud"
        nominal["CKM-Vud"] = float(tune.common("CKM")["CKM-Vud"])
    integrator_owner = f"{integrator}/{integrator_config}"
    q3max = float(tune.algorithm(integrator, integrator_config)["NSV-Q3Max"])
    internal["NSV-Q3Max"] = public_key(tune, integrator_owner, "NSV-Q3Max", q3max)
    nominal[internal["NSV-Q3Max"]] = q3max

    @jax.jit
    def total(values, energy):
        return sum(qel_tensor_totals.integral(tensor, profile, values, energy, rule, **masses).values[0]
                   for tensor, profile, masses in pieces)

    run = qe._energy_loop(total)

    def sigma(parameters, energies):
        values = {key: jnp.asarray(parameters[name], dtype=jnp.float64) for key, name in internal.items()}
        values.update({key: jnp.asarray(value, dtype=jnp.float64) for key, value in fixed.items()})
        return run(values, energies)

    # Lepton spectrum (docs/SPECTRA.md): GENIE samples the lepton of a SuSAv2 event from the tensor
    # contraction, for neutrinos as for electrons.
    @jax.jit
    def points(values, energy, eprime, cosine):
        limit = values["NSV-Q3Max"]
        point_values = {key: value for key, value in values.items() if key != "NSV-Q3Max"}

        def one(x):
            total = jnp.zeros(())
            for tensor, profile, masses in pieces:
                # GENIE's events lie in the lepton rectangle the total is integrated over.
                box = qel_tensor_totals.domain(energy, masses["final_mass"], limit, hit_mass=masses["hit_mass"],
                                               recoil_mass=masses["recoil_mass"])
                inside = ((x[0] > masses["final_mass"]) & (x[0] < energy) & (jnp.abs(x[1]) <= 1) & box.supported
                          & (energy - x[0] <= box.q0_upper) & (x[1] >= box.cosine_lower))
                kinetic = jnp.where(inside, x[0] - masses["final_mass"], 0.5 * (energy - masses["final_mass"]))
                value = qel_susav2_general.differential(
                    tensor, profile, point_values, energy, kinetic, jnp.where(inside, x[1], 1.0),
                    incident_mass=masses["incident_mass"], final_mass=masses["final_mass"]).values[0]
                total = total + jnp.where(inside, value, 0.0)
            return total

        return jax.lax.map(one, (eprime, cosine), batch_size=8)

    def spectrum(parameters, energy, eprime, cosine):
        values = {key: jnp.asarray(parameters[name], dtype=jnp.float64) for key, name in internal.items()}
        values.update({key: jnp.asarray(value, dtype=jnp.float64) for key, value in fixed.items()})
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(values, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    edge = float(pieces[0][0].q3[-1])
    q3max_name = internal["NSV-Q3Max"]
    weights = "Z/2 protons and N/2 neutrons" if em else "the number of struck nucleons"
    notes = [
        f"Carbon tensor{'s' if len(files) > 1 else ''} {' and '.join(files)}, times {weights}" + (
            "" if target == CARBON else
            f", scaled to {target} by kF_carbon/kF with the {table_name} table (row {row}) and shifted in q0 by the "
            "removal-energy difference") + ".",
        "GENIE integrates this with VEGAS at relative tolerance 5e-4; here a fixed Gauss-Legendre rule on the "
        "panels between tensor knots.",
        f"{q3max_name} is a live input without a gradient. The tensor ends at q3 = {edge:g} GeV: a rectangle with "
        f"Q3Max at or above {edge:g} contains all of it and the total does not depend on Q3Max; just below, the loss "
        "starts with zero slope, so a central finite difference at that value is not zero at any step. For a "
        "smaller Q3Max the value follows GENIE's rectangle, but autodiff through models/qel_tensor_totals.integral "
        "does not pass the three-step test: at Q3Max = 1.5 on carbon it agrees with finite differences at 3 GeV "
        "and is 1% off at 8 GeV.",
    ]
    if em:
        notes.append("The electromagnetic tensor files announce 401 rows in q0 and hold 400; the last row is zero, "
                     "as GENIE's reader leaves it.")
    notes.append("Spectrum: the tensor contraction itself, d2sigma/dT dcos at T = E' - m, zero outside the lepton "
                 "rectangle; GENIE samples the lepton from it before anything else.")
    differentiable = tuple(name for name in nominal if name != q3max_name)
    return Channel(generator, probe, target, owner, nominal, sigma, differentiable=differentiable, notes=tuple(notes),
                   spectrum=spectrum, scales=(internal[profile.scale_key],) if em else ())


def _rosenbluth(tune, config, probe, target, hit, accuracy):
    """Electron scattering on a free nucleon: genie::RosenbluthPXSec integrated by genie::QELXSec."""
    owner = f"{ROSENBLUTH}/{config}"
    settings = tune.algorithm(ROSENBLUTH, config)
    elastic = settings["ElasticFormFactorsModel"]
    if split_algorithm(elastic)[0] != "genie::BBA07ELFormFactorsModel":
        raise Unsupported(f"{owner} uses the elastic form factors {elastic}; only BBA07 is built")
    if settings.get("UseElFFTransverseEnhancement", False):
        raise Unsupported(f"{owner} with the transverse-enhancement form-factor model is not built")
    if split_algorithm(settings["XSec-Integrator"])[0] != "genie::QELXSec":
        raise Unsupported(f"{owner} is integrated by {settings['XSec-Integrator']}")
    nominal, names = qe._collect(tune, elastic, tune.algorithm(elastic), elastic_form_factors.elastic_parameter_keys("BBA07"))
    mass, proton = qe.NUCLEON_MASS[hit], hit == 2212
    # BBA07 builds the neutron form factors on the proton's, so a neutron depends on every
    # coefficient; a proton does not see the neutron's own, which stay at their XML values.
    own_neutron = [key for key in names if key.startswith(("BBA07-Gen-", "BBA07-Gmn-")) or key == "AnomMagnMoment-N"]
    fixed = {key: nominal.pop(names.pop(key)) for key in own_neutron} if proton else {}
    scale = float(settings["QEL-EM-XSecScale"])
    scale_name = public_key(tune, owner, "QEL-EM-XSecScale", scale)
    nominal[scale_name] = scale
    nominal["EM-Q2-min"] = float(tune.common("Kinematics")["EM-Q2-min"])
    # d sigma/d Q2 falls like 1/Q4 from the floor and then with the form factors:
    # Gauss-Legendre in log Q2 on panels that end at 0.1, 0.5 and 2 GeV^2.
    rule = gauss_legendre(16 if accuracy >= 1e-3 else 32)
    breaks = jnp.log(jnp.asarray([0.1, 0.5, 2.0]))

    def between(values, energy, low, high):
        """Integral of d sigma/d Q2 from low to high (inside GENIE's range), zero if the interval is empty."""
        floor = values["EM-Q2-min"]
        is_open = high > low
        a, b = jnp.log(jnp.where(is_open, low, 1.0)), jnp.log(jnp.where(is_open, high, 2.0))
        edges = jnp.sort(jnp.concatenate((jnp.stack([a, b]), jnp.clip(breaks, a, b))))
        widths = jnp.diff(edges)
        q2 = jnp.exp(edges[:-1, None] + widths[:, None] * rule.nodes).ravel()
        weights = (widths[:, None] * rule.weights).ravel() * q2
        form = elastic_form_factors.elastic_form_factors(
            "BBA07", {**fixed, **{key: values[name] for key, name in names.items()}}, q2, mass)
        density = free_elastic.rosenbluth_dq2(energy, q2, mass, form, proton=proton, alpha=ALPHA,
                                              scale=values[scale_name], lepton_mass=ELECTRON_MASS, q2_min=floor)
        return jnp.where(is_open, jnp.sum(weights * density), 0.0)

    @jax.jit
    def total(values, energy):
        return between(values, energy, *free_elastic.native_em_q2_limits(energy, mass, ELECTRON_MASS, values["EM-Q2-min"]))

    run = qe._energy_loop(total)

    def sigma(parameters, energies):
        return run({name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}, energies)

    @jax.jit
    def line(values, energy, e_edges, c_edges):
        # On the elastic line Q2 = 2 M (E - E') and Q2 falls as cos rises: a bin holds the Q2
        # interval common to its E' range, its cos range and GENIE's Q2 range.
        low, high = free_elastic.native_em_q2_limits(energy, mass, ELECTRON_MASS, values["EM-Q2-min"])
        by_energy = 2 * mass * (energy - e_edges)
        by_cosine = free_elastic.q2_from_cosine(energy, jnp.clip(c_edges, -1.0, 1.0), mass, ELECTRON_MASS)
        lower = jnp.maximum(low, jnp.maximum(by_energy[1:, None], by_cosine[None, 1:]))
        upper = jnp.minimum(high, jnp.minimum(by_energy[:-1, None], by_cosine[None, :-1]))
        flat = jax.lax.map(lambda x: between(values, energy, x[0], x[1]), (lower.ravel(), upper.ravel()), batch_size=16)
        return jnp.where(high > low, flat.reshape(lower.shape), 0.0)

    def spectrum_bins(parameters, energy, eprime_edges, cosine_edges):
        values = {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}
        return line(values, jnp.asarray(energy, jnp.float64), jnp.asarray(eprime_edges, jnp.float64),
                    jnp.asarray(cosine_edges, jnp.float64))

    notes = (
        f"Rosenbluth cross section with the {elastic} form factors, integrated over GENIE's electromagnetic Q2 "
        "range from EM-Q2-min; GENIE's formula treats the electron as massless.",
        "Spectrum: elastic scattering on a nucleon at rest is a line E'(cos), so there is no point density; "
        "spectrum_bins gives the line's integral across each (E', cos) bin.",
    )
    return Channel("QEL-EM", probe, target, owner, nominal, sigma, differentiable=tuple(nominal), notes=notes,
                   spectrum_bins=spectrum_bins)
