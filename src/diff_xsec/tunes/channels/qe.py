"""Quasi-elastic generators of a tune: QEL-CC (Nieves) and QEL-NC (Ahrens).

QEL-CC is genie::NievesQELCCPXSec integrated the way genie::NewQELXSec does it:
the differential cross section in the lepton-nucleon centre of mass is
integrated over the outgoing angles and averaged over the struck nucleon's
position and momentum drawn from genie::LocalFGM. GENIE takes that average by
Monte Carlo; here it is a fixed quadrature. Above
IntegralNuclearInfluenceCutoffEnergy GENIE keeps a single nucleon at rest at
the centre of the nucleus, which makes a step in the cross section at that
energy; the step is reproduced.

QEL-NC is genie::AhrensNCELPXSec integrated over Q2 for a nucleon at rest
(genie::QELXSec), times the number of struck nucleons and, in a nucleus, the
Fermi-gas suppression factor at the local Fermi momentum of the centre.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp

from ...core.contracts import Target as IonTarget
from ...models import free_weak, mec_empirical_nc, nuclear_coulomb, nuclear_general, nuclear_map
from ...models import nuclear_nieves_total as nieves
from ...models import nuclear_qel_com as com
from ...numerics.moving_boundary import gauss_legendre
from ..api import Channel, Unsupported
from . import qe_lines

NEUTRINOS = (12, 14, 16)
NUCLEON_MASS = {2212: free_weak.PROTON_MASS, 2112: free_weak.NEUTRON_MASS}
HBARC = nuclear_coulomb.Parameters().hbarc      # GeV fm
ALPHA = nuclear_coulomb.Parameters().alpha


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator == "QEL-CC":
        if tune.model("QEL-CC")[0] == "genie::LwlynSmithQELCCPXSec":
            from . import qe_llewellyn_smith
            return qe_llewellyn_smith.build(tune, generator, probe, target, accuracy=accuracy)
        if tune.model("QEL-CC")[0] == "genie::HybridXSecAlgorithm":
            from . import qe_susav2
            return qe_susav2.build(tune, generator, probe, target, accuracy=accuracy)
        if tune.model("QEL-CC")[0] == "genie::NievesQELCCPXSec" and _ion(target)[0] > 1:
            from . import qe_nieves_correlated
            if qe_nieves_correlated.selected(tune, target):
                return qe_nieves_correlated.build(tune, generator, probe, target, accuracy=accuracy)
        return _build_cc(tune, probe, target, accuracy)
    if generator == "QEL-NC":
        # In a nucleus the suppression uses the local Fermi momentum only if the
        # tune's default nuclear model is LocalFGM, otherwise the tabulated one.
        if _ion(target)[0] > 2 and tune.nuclear_model(None)[0] != "genie::LocalFGM":
            from . import qe_ahrens_fermi_gas
            return qe_ahrens_fermi_gas.build(tune, generator, probe, target, accuracy=accuracy)
        return _build_nc(tune, probe, target, accuracy)
    raise Unsupported(f"{generator} is not a quasi-elastic generator of this module")


# ---------------------------------------------------------------- helpers

def _ion(pdg):
    """(A, Z) of an ion code 10LZZZAAAI; free nucleons are 1000010010 and 1000000010."""
    if pdg // 100000000 != 10:
        raise ValueError(f"Target must be an ion code 10LZZZAAAI, got {pdg}")
    return (pdg // 10) % 1000, (pdg // 10000) % 1000


@lru_cache(maxsize=None)
def _ion_mass(pdg):
    """Nuclear mass in GeV from GENIE's particle table (what Target::Mass returns)."""
    root = Path(os.environ.get("DIFF_XSEC_GENIE_DATA", "/Users/pbarham/opt/genie-dev/data"))
    table = root / "evgen/catalogues/pdg/genie_pdg_table.txt"
    with open(table) as lines:
        for line in lines:
            fields = line.split()
            if len(fields) > 7 and fields[2] == str(pdg) and fields[5] == "Ion":
                return float(fields[7])
    raise Unsupported(f"Target {pdg} has no mass in {table}")


def _common_value(tune, key):
    """Value of a key as algorithms see it through CommonParam.xml, or None."""
    sets = tune.sets("CommonParam.xml")
    if key in sets.get("Tunable", {}):
        return sets["Tunable"][key]
    for name, values in sets.items():
        if key in values:
            return values[key]
    return None


def _public_name(tune, owner, key, value):
    """XML key, namespaced by its algorithm if that resolves it away from the common value."""
    common = _common_value(tune, key)
    return key if common is None or common == value else f"{owner}:{key}"


def _collect(tune, owner, settings, keys):
    """{public name: nominal value} and {internal key: public name} for keys of one algorithm."""
    nominal, names = {}, {}
    for key in keys:
        if key not in settings:
            raise Unsupported(f"{owner} does not define {key}")
        names[key] = _public_name(tune, owner, key, settings[key])
        nominal[names[key]] = float(settings[key])
    return nominal, names


def _energy_loop(kernel):
    """sigma(values, energies) from a compiled single-energy kernel."""
    def run(values, energies):
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        return jnp.stack([kernel(values, energies[i]) for i in range(energies.shape[0])])
    return run


def _local_fermi_gas(tune, target, what):
    """Check that the tune's nuclear model, for this target and as the map's
    default (which GENIE queries with an empty target), is LocalFGM."""
    for selected in (tune.nuclear_model(target), tune.nuclear_model(None)):
        if selected[0] != "genie::LocalFGM":
            raise Unsupported(f"{what} is implemented for genie::LocalFGM only; "
                              f"the tune selects {selected[0]}/{selected[1]}")
    return tune.nuclear_model(target)


# ---------------------------------------------------------------- QEL-CC

FORWARD_Q2_CUTS = (0.25, 1.0, 4.0, 16.0, 64.0)     # GeV^2


def _nieves_rule(accuracy):
    """(radial panels, quadrature orders) meeting a relative accuracy of the total.

    Orders are per panel: vertex radius, nucleon momentum, nucleon direction,
    outgoing cosine and azimuth in the centre of mass; the two scans bracket
    the Pauli and RPA kinks in the cosine before the panels are placed.

    For a nucleon at rest (free, or at the centre above
    IntegralNuclearInfluenceCutoffEnergy) the cosine is also cut where Q2 is
    0.25, 1, 4, 16 and 64 GeV^2. Without these the forward peak is missed at
    high energy: free-nucleon QE was 2% low at 63 GeV and 6% at 100 GeV, and
    nuclear QE above the cutoff +0.55% (neutrino) and -0.47% (antineutrino) off
    the official G18_10a spline; with them both agree to 3e-4.
    """
    if accuracy >= 1e-3:
        return 4, dict(radius=4, momentum=3, orientation=3, cosine=12, azimuth=12,
                       cosine_scan=6, rpa_scan=6, literal_coulomb=True, forward_q2_cuts=FORWARD_Q2_CUTS)
    return 4, dict(radius=8, momentum=4, orientation=4, cosine=16, azimuth=16,
                   cosine_scan=8, rpa_scan=8, literal_coulomb=True, forward_q2_cuts=FORWARD_Q2_CUTS)


def _form_factors(tune, settings):
    """Resolve the Llewellyn-Smith form-factor chain of the cross-section model."""
    ff_alg = settings["FormFactorsAlg"]
    if not ff_alg.startswith("genie::LwlynSmithFFCC/"):
        raise Unsupported(f"QEL-CC form factors {ff_alg} are not implemented")
    ff = tune.algorithm(ff_alg)
    elastic_alg, axial_alg = ff["ElasticFormFactorsModel"], ff["AxialFormFactorModel"]
    if elastic_alg.split("/")[0] != "genie::BBA07ELFormFactorsModel":
        raise Unsupported(f"QEL-CC elastic form factors {elastic_alg} are not implemented (BBA07 only)")
    if ff.get("UseElFFTransverseEnhancement", False):
        raise Unsupported("QEL-CC with the transverse-enhancement form-factor model is not implemented")
    axial = {"genie::DipoleAxialFormFactorModel": "Dipole",
             "genie::ZExpAxialFormFactorModel": "ZExp"}.get(axial_alg.split("/")[0])
    if axial is None:
        raise Unsupported(f"QEL-CC axial form factor {axial_alg} is not implemented")
    axial_settings, elastic_settings = tune.algorithm(axial_alg), tune.algorithm(elastic_alg)
    options = dict(axial_model=axial, kmax=4, q4_limit=True)
    if axial == "ZExp":
        options.update(kmax=int(axial_settings["QEL-Kmax"]), q4_limit=bool(axial_settings["QEL-Q4limit"]))
    nominal, names = {}, {}
    for key in free_weak.cc_parameter_keys(axial_model=axial, kmax=options["kmax"]):
        if key in ("CabibboAngle", "QEL-CC-XSecScale"):
            continue                                    # read by the cross-section model itself
        owner, source = ((axial_alg, axial_settings) if key.startswith("QEL-")
                         else (elastic_alg, elastic_settings))
        one, name = _collect(tune, owner, source, (key,))
        nominal.update(one)
        names.update(name)
    return nominal, names, options


def _build_cc(tune, probe, target, accuracy, *, rule=None):
    a, z = _ion(target)
    neutrino = probe > 0
    # CC QE needs a neutrino on a neutron or an antineutrino on a proton.
    if abs(probe) not in NEUTRINOS or (a - z if neutrino else z) == 0:
        return None
    algorithm, config = tune.model("QEL-CC")
    owner = f"{algorithm}/{config}"
    if algorithm != "genie::NievesQELCCPXSec":
        raise Unsupported(f"QEL-CC model {owner} is not implemented in tunes.channels.qe")
    settings = tune.algorithm(algorithm, config)
    if settings["XSec-Integrator"] != "genie::NewQELXSec/Default":
        raise Unsupported(f"{owner} with integrator {settings['XSec-Integrator']} is not implemented")
    if "QvalueShifterAlg" in settings:
        raise Unsupported(f"{owner} with a Q-value shifter is not implemented")
    if settings.get("PrintDebugData", False):
        raise Unsupported(f"{owner} with PrintDebugData (averaged-tensor debug branch) is not implemented")
    binding = settings.get("IntegralNucleonBindingMode", "UseNuclearModel")
    if binding != "UseNuclearModel":
        raise Unsupported(f"{owner} with IntegralNucleonBindingMode={binding} is not implemented")

    nominal, names, ff_options = _form_factors(tune, settings)
    ff_keys = tuple(names)
    own, own_names = _collect(tune, owner, settings, ("CabibboAngle", "QEL-CC-XSecScale"))
    nominal.update(own)
    names.update(own_names)
    ff_keys += ("CabibboAngle", "QEL-CC-XSecScale")

    hit, recoil = (2112, 2212) if neutrino else (2212, 2112)
    physics = dict(ff_options, gf=free_weak.FERMI_CONSTANT, pion_mass=free_weak.CHARGED_PION_MASS,
                   q2_min=free_weak.NATIVE_Q2_MIN, initial_mass=NUCLEON_MASS[hit],
                   final_mass=NUCLEON_MASS[recoil], lepton_mass=free_weak.LEPTON_MASSES[abs(probe)])
    panels, orders = rule if rule is not None else _nieves_rule(accuracy)
    orders = nieves.Rule(**orders)
    differentiable = [names[k] for k in ff_keys]
    notes = [f"Fixed quadrature replaces GENIE's Monte Carlo nucleon average "
             f"({panels}x{orders.radius} radii, {orders.momentum} momenta, {orders.orientation} directions, "
             f"{orders.cosine}x{orders.azimuth} angles per panel); GENIE's own spline carries a few 1e-3 of noise."]

    if a == 1:
        # Free nucleon: on shell and at rest, no medium effects, no nuclear parameters.
        spec = com.Spec(nieves.FreeTarget(neutrino), probe, "OnShell", False)
        state = com.State(jnp.zeros(3), 0., NUCLEON_MASS[hit], 0., 0., 0., 0., 0.)
        config_flags = nieves.NativeConfig(do_rpa=False, do_coulomb=False)

        def point(values, energy, **bins):
            ff = {key: values[names[key]] for key in ff_keys}
            return nieves.integral(ff, state, spec, energy, config=config_flags,
                                   rule=orders, **bins, **physics).values[0]
    else:
        model = _local_fermi_gas(tune, target, owner)
        registry = tune.algorithm(*model)
        momentum_dependent = bool(registry.get("LFG-MomentumDependentErmv", False))
        if (momentum_dependent or registry.get("LFG-ForcePositiveErmv", False)
                or registry.get("LFG-UseMBDistForNegativeErmv", False) or registry.get("SRC-Fraction", 0.) != 0.):
            raise Unsupported(f"{owner} with {model[0]}/{model[1]}: only the constant-removal-energy "
                              "local Fermi gas without a correlated tail is implemented")
        species = nuclear_general.Target(a, z, neutrino)
        child = nuclear_map.resolve_child(
            nuclear_map.Selection(nuclear_map.Algorithm(*model), "NuclearModel"), registry, species,
            global_fermi_table=registry.get("FermiMomentumTable", "Default"))
        nuclear_owner = f"{model[0]}/{model[1]}"
        removal_key = child.keys["removal"]
        nuclear_keys = ()
        if removal_key in registry:          # otherwise GENIE's binding-energy formula, no XML key
            one, name = _collect(tune, nuclear_owner, registry, (removal_key,))
            nominal.update(one)
            names.update(name)
            nuclear_keys = (removal_key,)
        control_keys = ["NUCL-R0", "IntegralNuclearInfluenceCutoffEnergy"]
        if "CoulombScale" in settings:
            control_keys.append("CoulombScale")
        one, name = _collect(tune, owner, settings, control_keys)
        nominal.update(one)
        names.update(name)
        cutoff_name = names["IntegralNuclearInfluenceCutoffEnergy"]
        differentiable += [names[k] for k in nuclear_keys]
        notes += [
            f"Step at {cutoff_name}={nominal[cutoff_name]:g} GeV: at or below it the nucleon is averaged "
            "over the nucleus, above it GENIE uses one nucleon at rest at the centre. The energy itself "
            "is on the averaged side. The cutoff has no derivative.",
            f"{names['NUCL-R0']} sets both the vertex range and the Coulomb radius; its derivative is not "
            "exposed because the vertex law is clipped by GENIE's rejection envelope.",
            "LFG-MomentumMax, LFG-MomentumCutOff and the SRC-Ermv keys do not enter without a correlated tail.",
        ]
        spec = com.Spec(species, probe, binding, bool(settings.get("DoPauliBlocking", True)))
        state = com.State(jnp.zeros(3), float(child.parameters.removal), _ion_mass(target), 0., 0., 0., 0., 0.)
        config_flags = nieves.NativeConfig(
            do_rpa=bool(settings.get("RPA", True)), do_coulomb=bool(settings.get("Coulomb", True)),
            coulomb_rmax_mode=settings.get("RmaxMode", "VertexGenerator"))

        def controls_of(values):
            r0 = values[names["NUCL-R0"]]
            scale = values[names["CoulombScale"]] if "CoulombScale" in names else 1.
            return nieves.Controls(r0, values[cutoff_name], nuclear_coulomb.Parameters(r0, scale, ALPHA, HBARC))

        def point(values, energy, **bins):
            ff = {key: values[names[key]] for key in ff_keys}
            live = nuclear_map.with_xml(child, {key: values[names[key]] for key in nuclear_keys})
            return nieves.integral(ff, state, spec, energy, config=config_flags, controls=controls_of(values),
                                   rule=orders, child=live, radial_panels=panels, **bins, **physics).values[0]

        # GENIE's event convention (QELEventGenerator): the vertex radius is drawn first (VertexGenerator, by the
        # density) and kept, and only the nucleon momentum and the lepton angles are thrown again in the
        # accept-reject loop, so every radius gives one event. The event spectrum is sigma times the vertex average
        # of each radius's normalised spectrum, sum_r w_r bin_r / sigma_r; the plain average sum_r w_r bin_r (the
        # NewQELXSec integral with the bin as limits, spectrum_bins_raw) also weights a radius by its cross section.
        def vertex_weights(values):
            return nieves.generated_vertex_rule(child, controls_of(values), config_flags, orders, NUCLEON_MASS[hit],
                                                radial_panels=panels).weights

        radii = int(vertex_weights({name: jnp.asarray(value, jnp.float64) for name, value in nominal.items()}).shape[0])

        def radial(values, energy, **bins):
            """Each vertex radius's term of the integral (its weight times its value), shape (radii,)."""
            return jax.lax.map(lambda i: point(values, energy, _radial_part=(i, 1), **bins), jnp.arange(radii))

        radial_total = jax.jit(radial)
        radial_bin = jax.jit(lambda values, energy, bounds: radial(values, energy, energy_bin=(bounds[0], bounds[1]),
                                                                  cosine_bin=(bounds[2], bounds[3])))
        weights_of = jax.jit(vertex_weights)

    kernel = jax.jit(point)
    run = _energy_loop(kernel)

    def sigma(parameters, energies):
        return run({name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}, energies)

    # Lepton spectrum (docs/SPECTRA.md): GENIE averages the struck nucleon (NewQELXSec), so only
    # integrals over lab-lepton regions are defined; the same integral with the bin as limits.
    in_bin = jax.jit(lambda values, energy, bounds: point(values, energy, energy_bin=(bounds[0], bounds[1]),
                                                           cosine_bin=(bounds[2], bounds[3])))

    def grid(eprime_edges, cosine_edges):
        """The (n_E' x n_cos, 4) regions of a grid of bins, E' major."""
        e, c = jnp.asarray(eprime_edges, jnp.float64), jnp.asarray(cosine_edges, jnp.float64)
        e_lo, c_lo = jnp.meshgrid(e[:-1], c[:-1], indexing="ij")
        e_hi, c_hi = jnp.meshgrid(e[1:], c[1:], indexing="ij")
        return jnp.stack([e_lo.ravel(), e_hi.ravel(), c_lo.ravel(), c_hi.ravel()], axis=1)

    def values_of(parameters):
        return {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}

    def spectrum_regions_raw(parameters, energy, regions):
        values, energy, regions = values_of(parameters), jnp.asarray(energy, jnp.float64), jnp.asarray(regions, jnp.float64)
        return jnp.stack([in_bin(values, energy, regions[k]) for k in range(regions.shape[0])])

    def spectrum_bins_raw(parameters, energy, eprime_edges, cosine_edges):
        shape = (jnp.shape(eprime_edges)[0] - 1, jnp.shape(cosine_edges)[0] - 1)
        return spectrum_regions_raw(parameters, energy, grid(eprime_edges, cosine_edges)).reshape(shape)

    spectrum_regions, spectrum_bins = spectrum_regions_raw, spectrum_bins_raw
    if a > 1:
        def spectrum_regions(parameters, energy, regions):
            values, energy = values_of(parameters), jnp.asarray(energy, dtype=jnp.float64)
            try:
                above = bool(energy > values[cutoff_name])
            except jax.errors.ConcretizationTypeError as error:
                raise ValueError("QEL-CC event bins need a concrete beam energy and cutoff") from error
            if above:           # one nucleon at rest at the centre: one state, the event spectrum is the plain one
                return spectrum_regions_raw(parameters, energy, regions)
            regions = jnp.asarray(regions, jnp.float64)
            # the per-radius totals, once for all the regions of this energy
            terms, w = radial_total(values, energy), weights_of(values)
            # sum_r w_r bin_r / sigma_r times sigma, with each radius's term w_r bin_r: factor_r = sigma w_r / (w_r sigma_r) / sum w
            factor = jnp.where(terms > 0, jnp.sum(terms) * w / jnp.where(terms > 0, terms, 1.) / jnp.sum(w), 0.)
            return jnp.stack([jnp.dot(factor, radial_bin(values, energy, regions[k])) for k in range(regions.shape[0])])

        def spectrum_bins(parameters, energy, eprime_edges, cosine_edges):
            shape = (jnp.shape(eprime_edges)[0] - 1, jnp.shape(cosine_edges)[0] - 1)
            return spectrum_regions(parameters, energy, grid(eprime_edges, cosine_edges)).reshape(shape)

    notes.append("Spectrum: bin integrals only (spectrum_bins). The nucleon average of the total, with the bin in "
                 "lepton energy and cosine as integration limits; a free nucleon or a nucleon at rest above the "
                 "cutoff gives the elastic line's share of each bin.")
    if a > 1:
        notes.append("Spectrum on a nucleus in GENIE's event convention: QELEventGenerator keeps the vertex radius drawn by "
                     "the density and rethrows only the nucleon momentum and the lepton angles, so each radius's spectrum "
                     "enters normalised: sigma x sum_r w_r bin_r / sigma_r (spectrum_bins). spectrum_bins_raw is the "
                     "plain average sum_r w_r bin_r, in which a radius also counts by its cross section; the two have "
                     "the same plane integral, sigma.")
    if a == 1 and neutrino:
        notes.append("Spectrum on a free neutron: the lepton takes up to M_n - M_p (1.3 MeV) more than the beam energy. "
                     "Bins that stop at E' = E leave out the most forward part, 0.5% of the muon-neutrino total at 1 GeV.")
    return Channel(name="QEL-CC", probe=probe, target=target, algorithm=owner, parameters=nominal,
                   sigma=sigma, differentiable=tuple(differentiable), notes=tuple(notes), spectrum_bins=spectrum_bins,
                   spectrum_bins_raw=spectrum_bins_raw if a > 1 else None, spectrum_regions=spectrum_regions,
                   spectrum_regions_raw=spectrum_regions_raw if a > 1 else None)


# ---------------------------------------------------------------- QEL-NC

def _build_nc(tune, probe, target, accuracy):
    if abs(probe) not in NEUTRINOS:
        return None
    a, z = _ion(target)
    algorithm, config = tune.model("QEL-NC")
    owner = f"{algorithm}/{config}"
    if algorithm != "genie::AhrensNCELPXSec":
        raise Unsupported(f"QEL-NC model {owner} is not implemented in tunes.channels.qe")
    settings = tune.algorithm(algorithm, config)
    if settings["XSec-Integrator"].split("/")[0] != "genie::QELXSec":
        raise Unsupported(f"{owner} with integrator {settings['XSec-Integrator']} is not implemented")
    if a == 2:
        raise Unsupported(f"{owner} on deuterium uses GENIE's tabulated suppression, not implemented here")
    nominal, names = _collect(tune, owner, settings, free_weak.AHRENS_KEYS)
    hits = [h for h, count in ((2212, z), (2112, a - z)) if count > 0]
    order = 12 if accuracy >= 1e-3 else 24
    notes = [f"Q2 integral for a nucleon at rest, Gauss-Legendre order {order} per panel."]

    if a == 1:
        def point(values, energy):
            p = {key: values[names[key]] for key in free_weak.AHRENS_KEYS}
            return free_weak.q2_integral("AhrensNC", p, energy, probe_pdg=probe, hit_pdg=hits[0],
                                         order=2 * order, mass=NUCLEON_MASS[hits[0]],
                                         gf=free_weak.FERMI_CONSTANT)

        def window(values, energy, hit, lower, upper):
            p = {key: values[names[key]] for key in free_weak.AHRENS_KEYS}
            return free_weak.q2_integral("AhrensNC", p, energy, probe_pdg=probe, hit_pdg=hit, order=2 * order,
                                         mass=NUCLEON_MASS[hit], gf=free_weak.FERMI_CONSTANT,
                                         q2_lower=lower, q2_upper=upper)
    else:
        _local_fermi_gas(tune, target, owner + " nuclear suppression")
        ion, rule = IonTarget(target, a, z), gauss_legendre(order)
        notes.append("Fermi-gas suppression at the local Fermi momentum of the nuclear centre, "
                     "where GENIE's spline integration leaves the struck nucleon.")

        def point(values, energy):
            p = {key: values[names[key]] for key in free_weak.AHRENS_KEYS}
            return sum(mec_empirical_nc.ahrens_local_total(
                p, energy, rule, target=ion, probe_pdg=probe, hit_pdg=hit, radius=0.,
                mass=NUCLEON_MASS[hit], hbarc=HBARC, gf=free_weak.FERMI_CONSTANT).value for hit in hits)

        def window(values, energy, hit, lower, upper):
            p = {key: values[names[key]] for key in free_weak.AHRENS_KEYS}
            return qe_lines.ahrens_local_between(p, energy, rule, lower, upper, target=ion, probe_pdg=probe, hit_pdg=hit,
                                                 radius=0., mass=NUCLEON_MASS[hit], hbarc=HBARC, gf=free_weak.FERMI_CONSTANT)

    run = _energy_loop(jax.jit(point))

    def sigma(parameters, energies):
        return run({name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}, energies)

    # Lepton spectrum (docs/SPECTRA.md): the outgoing neutrino of a nucleon at rest lies on a line
    # E'(cos); a bin holds the part of the Q2 integral inside both its E' and its cos range.
    @jax.jit
    def line(values, energy, e_edges, c_edges):
        total = jnp.zeros((e_edges.shape[0] - 1, c_edges.shape[0] - 1))
        for hit in hits:
            lower, upper = qe_lines.massless_window(energy, NUCLEON_MASS[hit], e_edges, c_edges)
            is_open = upper > lower
            flat = jax.lax.map(lambda x: window(values, energy, hit, x[0], x[1]),
                               (jnp.where(is_open, lower, 0.1).ravel(), jnp.where(is_open, upper, 0.2).ravel()), batch_size=16)
            total = total + jnp.where(is_open, flat.reshape(lower.shape), 0.0)
        return total

    def spectrum_bins(parameters, energy, eprime_edges, cosine_edges):
        values = {name: jnp.asarray(parameters[name], dtype=jnp.float64) for name in nominal}
        return line(values, jnp.asarray(energy, jnp.float64), jnp.asarray(eprime_edges, jnp.float64),
                    jnp.asarray(cosine_edges, jnp.float64))

    notes.append("Spectrum: bin integrals only (spectrum_bins). The outgoing neutrino of a nucleon at rest, the "
                 "state of the total, lies on the elastic line E'(cos).")
    return Channel(name="QEL-NC", probe=probe, target=target, algorithm=owner, parameters=nominal,
                   sigma=sigma, differentiable=tuple(nominal), notes=tuple(notes), spectrum_bins=spectrum_bins)
