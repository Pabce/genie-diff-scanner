"""RES-EM: electroproduction of resonances with genie::BergerSehgalRESPXSec2014 (GEM21_11a).

For a charged lepton the Berger-Sehgal algorithm is the Rein-Sehgal model with
the photon in place of the W: transverse and longitudinal helicity amplitudes
of each resonance on the proton or the neutron, a dipole vector form factor
with RES-Mv, the oscillator parameter RES-Omega, and a Breit-Wigner in W
normalised up to MaxNWidth* widths above the pole and cut at Wcut. The
coupling is GENIE's compiled fine-structure constant, and Q2 starts at the
tune's EM-Q2-min. The axial inputs (RES-Ma, RES-Zeta, RES-CA50) and the GVCAL
coefficients do not enter.

GENIE's total (ReinSehgalRESXSecFast) is, as for neutrinos, a sum over the
tune's resonance list and over struck protons and neutrons of the integral of
d2sigma/dW dQ2 for a nucleon at rest; a nucleus is Z*sigma_p + N*sigma_n.

The density is the existing kernel ``models.res_em.raw_channels``. This module
resolves the tune's XML, integrates in (W, log Q2) and sums.

The lepton spectrum (docs/SPECTRA.md) is that density folded over the nuclear
state of GENIE's event chain by ``models.inelastic_fold``; on a free nucleon it
is the density times the Jacobian from (W, Q2) to (E', cos).
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp

from ..api import Channel, Unsupported
from ..resolve import split_algorithm
from ...models import event_fold, inelastic_bound, inelastic_fold, res_em
from ...models.inelastic_common import Common, mass, supported
from ...models.tensor_em import GEV2_TO_NB
from ...numerics.moving_boundary import gauss_legendre
from . import fold_local_fgm, res

ELECTRON = 11
# Fold for accuracy 1e-2 (inelastic_fold.Grouped): native momentum bins per node, W nodes per panel (the panels
# end at every pole and half a width to each side), azimuth nodes, W panels a node may reach.
COARSE_ORDERS = (4, 4, 4, 32)
EVENT_NOTE = ("Spectrum: GENIE's event convention (models.event_fold). GENIE picks each resonance on a proton or a neutron "
              "by its spline and then samples W, Q2 for the moved nucleon, so every nuclear state gives one event: the "
              "density of each resonance is divided by its integral over the state's W, Q2 limits and multiplied by its "
              "spline. spectrum_raw is the state average itself, in which a state counts by its cross section.")
WIDTH_KEYS = ("MaxNWidthForN0Res", "MaxNWidthForGNRes", "MaxNWidthForN2Res")   # oscillator level 0, 1, 2


def _normalisation_order(accuracy):
    """Nodes per panel of the Breit-Wigner normalisation integral (models.res_em.normalizations)."""
    return 64 if accuracy >= 1e-3 else 128


@lru_cache(maxsize=None)
def _total(included, orders, normalisation_order):
    """Compiled (resonance parameters, common inputs, energy, neutron) -> cross section of one free nucleon."""
    w_rule, q_rule, norm_rule = gauss_legendre(orders[0]), gauss_legendre(orders[1]), gauss_legendre(normalisation_order)
    weights = jnp.asarray(included, dtype=jnp.float64)
    level = jnp.asarray(res_em.INDEX)

    def one(p, c, energy, neutron):
        m, ml = mass(c, neutron), c.electron_mass
        s = m * m + 2 * m * energy + ml * ml
        root = jnp.sqrt(s)
        # W from GENIE's lower limit to the smaller of Wcut and the kinematic end. Panels end at
        # the pion threshold of the line shape, at every pole and at every normalisation cap.
        w_low = c.neutron_mass + 2e-6
        w_high = jnp.maximum(w_low, jnp.minimum(c.wcut, root - ml - 1e-6))
        masses, widths = jnp.asarray(p.masses), jnp.asarray(p.widths)
        caps = masses + jnp.minimum(jnp.asarray(p.nwidths)[level], p.nwidths[1]) * widths
        threshold = (c.proton_mass + c.neutron_mass) / 2 + c.neutral_pion_mass
        edges = jnp.sort(jnp.clip(jnp.concatenate((jnp.stack([w_low, w_high, threshold]), masses, caps)), w_low, w_high))
        panel = jnp.diff(edges)
        w = (edges[:-1, None] + panel[:, None] * w_rule.nodes).ravel()
        w_weight = (panel[:, None] * w_rule.weights).ravel()

        # Q2 limits at each W (centre-of-mass momenta, as in inelastic_common.kinematic_edges).
        incoming = (s - m * m - ml * ml) / (2 * root)
        outgoing = (s + ml * ml - w * w) / (2 * root)
        momentum = jnp.sqrt(jnp.maximum(outgoing * outgoing - ml * ml, 0.0))
        q_low = jnp.maximum(c.q2_min, 2 * incoming * (outgoing - momentum) - ml * ml)
        q_high = 2 * incoming * (outgoing + momentum) - ml * ml
        is_open = q_high > q_low
        a, b = jnp.log(jnp.where(is_open, q_low, 1.0)), jnp.log(jnp.where(is_open, q_high, 2.0))
        q2 = jnp.exp(a[:, None] + (b - a)[:, None] * q_rule.nodes)
        q_weight = (b - a)[:, None] * q_rule.weights * q2

        norms = res_em.normalizations(p, c, norm_rule)

        def density(w_value, q2_value):
            return jax.lax.cond(supported(c, energy, w_value, q2_value, neutron),
                                lambda: jnp.dot(weights, res_em.raw_channels(p, c, energy, w_value, q2_value, neutron, norms)),
                                lambda: jnp.zeros(()))

        values = jax.vmap(jax.vmap(density, in_axes=(None, 0)))(w, q2)
        inner = jnp.where(is_open, jnp.sum(q_weight * values, axis=1), 0.0)
        return jnp.dot(w_weight, inner) / GEV2_TO_NB

    return jax.jit(one)


def _fold_orders(accuracy):
    """Gauss-Legendre nodes per momentum panel, per W panel and in azimuth of the nuclear fold."""
    return inelastic_fold.orders_for(accuracy, coarse=COARSE_ORDERS)


def fold_kernel(p, c, neutron, norms, weights):
    """The electromagnetic resonance model as models.inelastic_fold takes it: the summed
    density in GeV^-3, GENIE's electromagnetic W, Q2 limits inverted for the rest-frame
    energy, and the W values where the density is cut (Wcut, the normalisation caps) or peaks."""
    level = jnp.asarray(res_em.INDEX)
    caps = jnp.asarray(p.masses) + jnp.minimum(jnp.asarray(p.nwidths)[level], p.nwidths[1]) * jnp.asarray(p.widths)
    hard = jnp.stack([jnp.asarray(c.neutron_mass + 2e-6), jnp.asarray(c.wcut, jnp.float64),
                      jnp.asarray((c.proton_mass + c.neutron_mass) / 2 + c.neutral_pion_mass)])
    # Panels also end at every pole and half a width to each side of it: a nuclear state
    # reaches a few hundred MeV of W, and six nodes across a whole Delta peak are 1% off.
    # Two resonances have their pole at the tune's Wcut, 1.7 GeV, and a normalisation cap can
    # sit on another resonance's pole. An edge that only helps the quadrature must then move
    # with that limit, or part of the derivative with respect to it is lost.
    poles, half = jnp.asarray(p.masses), jnp.asarray(p.widths) / 2
    helpers = jnp.concatenate([poles, poles - half, poles + half])
    helpers = inelastic_fold.tie_to_moving(helpers, jnp.concatenate([jnp.asarray(c.wcut, jnp.float64)[None], caps]))
    squares = jnp.concatenate([hard, caps, helpers]) ** 2
    zero = jnp.zeros_like(squares)
    return inelastic_fold.Kernel(
        densities=(lambda er, m, w, q2: jnp.dot(weights, res_em.raw_channels(p, c, er, w, q2, neutron, norms)) / GEV2_TO_NB,),
        minimum_energy=lambda m, w, q2: inelastic_bound.minimum_energy(c, m, w, q2, neutron, False)[None],
        boundaries=lambda q2: (zero, zero, squares),
        w_floor=c.neutron_mass + 2e-6, q2_floor=c.q2_min)


def _spectrum(included, species, counts, orders, normalisation_order):
    """Compiled (resonance parameters, common inputs, energy, E' array, cos array) -> d2sigma/dE' dcos, GeV^-3.

    ``species`` maps neutron flags to nuclear species for a nucleus, or is None
    for free nucleons at rest (``counts`` then gives how many of each)."""
    rule, norm_rule = inelastic_fold.rules(*orders), gauss_legendre(normalisation_order)
    weights = jnp.asarray(included, dtype=jnp.float64)

    def points(p, c, energy, eprime, cosine):
        # the normalisations depend on the parameters only: once per call, not once per lepton point
        norms = res_em.normalizations(p, c, norm_rule)
        kernels = [fold_kernel(p, c, neutron, norms, weights) for neutron, _ in counts]

        def one(eprime_value, cosine_value):
            inside = (eprime_value > c.electron_mass) & (eprime_value < energy) & (jnp.abs(cosine_value) < 1)
            lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime_value, 0.5 * energy), jnp.where(inside, cosine_value, 0.0),
                                     c.electron_mass, c.electron_mass)
            total = jnp.zeros(())
            for (neutron, count), kernel in zip(counts, kernels):
                if species is None:
                    total = total + inelastic_fold.at_rest(count, mass(c, neutron), lab, kernel)[0]
                else:
                    total = total + inelastic_fold.spectrum(species[neutron], lab, kernel, rule)[0]
            return jnp.where(inside, total, 0.0)

        return inelastic_fold.map_points(one, eprime, cosine)

    return jax.jit(points)


def _event_spectrum(included, species, counts, orders, normalisation_order):
    """The same in GENIE's event convention (models.event_fold): compiled (resonance parameters, common
    inputs, total of each struck species, energy, E' array, cos array) -> d2sigma/dE' dcos, GeV^-3.

    GENIE picks a resonance on a proton or a neutron by its spline, then samples W, Q2 for the moved
    nucleon: each resonance's density is divided by its own integral over the state's limits. The
    spline of a resonance is the species' total shared among the resonances as for a nucleon at rest."""
    rule, norm_rule = inelastic_fold.rules(*orders), gauss_legendre(normalisation_order)
    weights = jnp.asarray(included, dtype=jnp.float64)
    bounds = {neutron: event_fold.mass_range(species[neutron]) for neutron, _ in counts}

    def points(p, c, totals, energy, eprime, cosine):
        norms = res_em.normalizations(p, c, norm_rule)
        limits = event_fold.em_limits(c.electron_mass, c.q2_min)
        level = jnp.asarray(res_em.INDEX)
        caps = jnp.asarray(p.masses) + jnp.minimum(jnp.asarray(p.nwidths)[level], p.nwidths[1]) * jnp.asarray(p.widths)
        # W edges of a state's integral: the cuts, and the poles; a pole on Wcut or on a cap moves with it (tie_to_moving)
        cut = jnp.asarray(c.wcut, jnp.float64)
        poles = inelastic_fold.tie_to_moving(jnp.asarray(p.masses), jnp.concatenate([cut[None], caps]))
        marks = jnp.concatenate([poles, caps, jnp.stack([cut, jnp.asarray((c.proton_mass + c.neutron_mass) / 2 + c.neutral_pion_mass)])])
        kernels = []
        for index, (neutron, _) in enumerate(counts):
            raw = fold_kernel(p, c, neutron, norms, weights)

            def components(er, m, w, q2, neutron=neutron):
                return weights * res_em.raw_channels(p, c, er, w, q2, neutron, norms) / GEV2_TO_NB

            table = event_fold.table(components, raw, limits, energy, c.electron_mass, bounds[neutron], edges=lambda m: marks)
            rest = event_fold.state_totals(components, raw, limits, energy, mass(c, neutron), marks)
            whole = jnp.sum(rest)
            rates = jnp.where(whole > 0, totals[index] * rest / jnp.where(whole > 0, whole, 1.0), 0.0)
            kernels.append(event_fold.kernel(raw, components, limits, table, rates))

        def one(eprime_value, cosine_value):
            inside = (eprime_value > c.electron_mass) & (eprime_value < energy) & (jnp.abs(cosine_value) < 1)
            lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime_value, 0.5 * energy), jnp.where(inside, cosine_value, 0.0),
                                     c.electron_mass, c.electron_mass)
            total = jnp.zeros(())
            for (neutron, _), kernel in zip(counts, kernels):
                # the rates count the struck nucleons
                total = total + inelastic_fold.spectrum(inelastic_fold.recount(species[neutron], 1.0), lab, kernel, rule)[0]
            return jnp.where(inside, total, 0.0)

        return inelastic_fold.map_points(one, eprime, cosine)

    return jax.jit(points)


def build(tune, generator, probe, target, *, accuracy=1e-3):
    if generator != "RES-EM":
        raise Unsupported(f"{generator} is not built by tunes.channels.res_berger_sehgal_em")
    nucleons = res._nucleons(target)
    # The electromagnetic list is for charged leptons on a nucleon or nucleus.
    if abs(probe) in (12, 14, 16) or nucleons is None:
        return None
    if probe != ELECTRON:
        raise Unsupported(f"RES-EM for probe {probe}: only electrons are built")
    algorithm, config = tune.model(generator)
    owner = f"{algorithm}/{config}"
    if algorithm != res.ALGORITHM:
        raise Unsupported(f"RES-EM uses {owner}; only {res.ALGORITHM} is built for electrons")
    try:
        xml = {**res.SOURCE_DEFAULTS, **tune.algorithm(algorithm, config)}
    except KeyError as error:
        raise Unsupported(str(error)) from None
    z, n = nucleons

    if xml["minibooneGV"] or xml["GVSaritaSchwinger"]:
        raise Unsupported(f"{owner}: only the dipole vector form factor is built for electrons")
    if not (xml["BreitWignerWeight"] and xml["BreitWignerNorm"]):
        raise Unsupported(f"{owner}: the kernel always applies the normalised Breit-Wigner weight")
    integrator = xml.get("XSec-Integrator")
    if integrator is None or split_algorithm(integrator)[0] not in res.INTEGRATORS:
        raise Unsupported(f"{owner}: integrator {integrator} is not the W,Q2 resonance integral")
    if bool(xml.get("UsePauliBlockingForRES", tune.algorithm(integrator)["UsePauliBlockingForRES"])) and z + n > 1:
        raise Unsupported(f"{owner}: Pauli blocking is not built for electrons")
    resonances = res._resonances(tune, generator, "EM")
    included = tuple(1.0 if index in resonances else 0.0 for index in range(len(res_em.NAMES)))

    # Nominal values, each from where GENIE reads it. A key keeps its XML name unless this
    # configuration overrides the value the algorithm's Default set sees.
    reference = {**res.SOURCE_DEFAULTS, **tune.algorithm(algorithm, "Default")}
    values = {key: float(xml[key]) for key in ("RES-EM-XSecScale", "RES-Mv", "RES-Omega") + WIDTH_KEYS}
    join = bool(xml["UseDRJoinScheme"])
    if join:
        values["Wcut"] = float(xml["Wcut"])
    names = {key: key if value == reference.get(key) else f"{owner}:{key}" for key, value in values.items()}
    # KPhaseSpace::GetQ2MinEM: the floor comes from the Kinematics list of CommonParam.xml.
    values["EM-Q2-min"] = float(tune.common("Kinematics")["EM-Q2-min"])
    names["EM-Q2-min"] = "EM-Q2-min"
    nominal = {names[key]: value for key, value in values.items()}

    constants = res_em.Parameters()          # pole masses and widths of GENIE's resonance table
    kernel = _total(included, res._orders(accuracy), _normalisation_order(accuracy))
    species = tuple((neutron, count) for neutron, count in ((False, z), (True, n)) if count)

    def inputs(parameters):
        get = lambda key: jnp.asarray(parameters[names[key]], dtype=jnp.float64)
        p = res_em.Parameters(scale=get("RES-EM-XSecScale"), mv=get("RES-Mv"), omega=get("RES-Omega"),
                              masses=constants.masses, widths=constants.widths,
                              nwidths=tuple(get(key) for key in WIDTH_KEYS))
        return p, Common(wcut=get("Wcut") if join else res.NO_JOIN_WCUT, q2_min=get("EM-Q2-min"))

    def sigma(parameters, energies):
        p, c = inputs(parameters)
        energies = jnp.atleast_1d(jnp.asarray(energies, dtype=jnp.float64))
        if energies.shape[0] == 0:
            return jnp.zeros((0,))
        return jnp.stack([sum(count * kernel(p, c, energy, neutron) for neutron, count in species)
                          for energy in energies])

    notes = [
        "Sum over the tune's resonance list and struck nucleons of the W,Q2 integral for a nucleon at rest; "
        "a nucleus is Z*sigma_p + N*sigma_n as in GENIE, with no nuclear-model fold.",
        "GENIE interpolates a cache of free-nucleon totals in energy; its spline knots differ from this direct "
        "integral by up to 1.4e-3 below 1.5 GeV and by 1e-5 above (at the cache's own knots they agree to 1e-5).",
        "The Breit-Wigner normalisation is integrated to the cap set by MaxNWidth*, with the cap inside the "
        "derivative. Derivatives with respect to Wcut and MaxNWidth* are undefined where two upper W limits coincide.",
        "RES-Ma, RES-Zeta, RES-CA50, the GVCAL coefficients and FineStructureConstant are read by GENIE but do "
        "not enter the electromagnetic cross section (the coupling is the compiled constant).",
    ]
    if not join:
        notes.append("UseDRJoinScheme is false: no Wcut, as in GENIE.")

    # Lepton spectrum: folded over the nuclear state on a nucleus, the density itself on a free nucleon.
    spectrum = None
    try:
        nuclear, fold_notes = fold_local_fgm.species(tune, generator, target) if z + n > 1 else (None, (
            "Spectrum on a free nucleon: the density times the Jacobian 2 M p p' / W from (W, Q2) to (E', cos).",))
    except Unsupported as error:
        notes.append(f"No spectrum: {error}")
    else:
        notes.extend(fold_notes)
        points = _spectrum(included, nuclear, species, _fold_orders(accuracy), _normalisation_order(accuracy))

        def spectrum_raw(parameters, energy, eprime, cosine):
            p, c = inputs(parameters)
            eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
            values = points(p, c, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel())
            return values.reshape(eprime.shape)

        spectrum = spectrum_raw
        if nuclear is not None:
            event_points = _event_spectrum(included, nuclear, species, _fold_orders(accuracy), _normalisation_order(accuracy))

            def spectrum(parameters, energy, eprime, cosine):
                p, c = inputs(parameters)
                energy = jnp.asarray(energy, jnp.float64)
                totals = jnp.stack([count * kernel(p, c, energy, neutron) for neutron, count in species])
                eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
                return event_points(p, c, totals, energy, eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

            notes.append(EVENT_NOTE)

    return Channel(name=generator, probe=probe, target=target, algorithm=owner, parameters=nominal,
                   sigma=sigma, differentiable=tuple(nominal), notes=tuple(notes), spectrum=spectrum,
                   spectrum_raw=spectrum_raw if nuclear is not None and spectrum is not None else None,
                   scales=(names["RES-EM-XSecScale"],))
