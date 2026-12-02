"""Lepton spectrum of weak deep inelastic scattering (DIS-CC, DIS-NC) with KNOTunedQPMDISPXSec.

On a nucleus GENIE moves the struck nucleon before it samples the DIS
kinematics, so the spectrum is the free-nucleon density folded over the
nuclear state (``models.inelastic_fold``, docs/SPECTRA.md). The density is the
model of the event chain, struck quark by struck quark: ``models.dis_general
.qpm_dxy`` evaluated on the nucleus at the beam energy of the nucleon's rest
frame, times GENIE's cached low-W factor. As in an event (and unlike the
spline total, which is built from free nucleons), the structure functions
carry the nuclear modification, the kinematics take the off-shell nucleon mass
and the propagator the PDG one, and the low-W factor is the 300-knot spline in
the W reconstructed with the PDG mass.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ...assets import grv98
from ...core import Current, Target
from ...models import charm_dis, dis_general, dis_structure, event_fold, inelastic_fold, kno_cached
from ...models import inelastic_phase_space as phase
from ..api import Unsupported
from . import fold_local_fgm
from .res_fold import minimum_energy

MP, MN = 0.938272081, 0.939565413
STRUCTURE = dis_structure.Constants()
PDF_FILE = "GRV98lo_patched.LHgrid"
# Fixed W values that only split the quadrature: a nuclear state reaches a few hundred MeV of W
# and the integrand follows the PDF grid in x. Every 50 MeV up to 2 GeV, then 14 steps to 8 GeV.
W_GRID = tuple(np.concatenate((np.linspace(1.10, 2.0, 19), np.geomspace(2.0, 8.0, 15)[1:])).tolist())
# W edges for the integral of the density over one state's limits (the event convention): every 200 MeV to 2 GeV, then wider.
TABLE_GRID = (1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 3.0, 4.0, 5.5, 8.0)
EVENT_NOTE = ("Spectrum: GENIE's event convention (models.event_fold). GENIE picks each struck quark of a proton or a neutron by its spline and then samples "
              "W, Q2 for the moved nucleon, so every nuclear state gives one event: the density of each one is divided "
              "by its integral over the state's W, Q2 limits and multiplied by its spline. spectrum_raw is the state "
              "average itself, in which a state counts by its cross section.")


def trees(p):
    """The flat parameter dictionary of tunes.channels.dis as the model's consumer trees."""
    tree = {"xsec": {}, "structure": {}, "pdf": {}, "charm": {}, "charm_pdf": {}}
    top, hadronizer = {}, {}
    for key, value in p.items():
        role, _, rest = key.partition(":")
        if role == "dis":
            consumer, _, name = rest.partition(":")
            tree[consumer][name] = value
        elif role == "join":
            top[rest] = value
        elif role == "hadronizer":
            hadronizer[rest] = value
    hadronizer["Wcut"] = top["Wcut"]          # the hadronizer takes Wcut from the join, as in the total
    return tree, top, hadronizer


def fold_kernel(grid, p, *, target, hit, probe, current, lepton_mass, quarks, flags, charm_threshold=True,
                constants=phase.Constants(), parts=False):
    """The weak DIS model as models.inelastic_fold takes it: d2sigma/dW dQ2 (GeV^-5, already
    times the number of struck nucleons), the weak event limits with the pion floor of DIS
    inverted for the rest-frame energy, and the W values where the density has a kink.

    ``charm_threshold``: QPMDISPXSec subtracts the charm cross section from CC DIS. GENIE's
    DIS kinematics generator leaves the model's kinematic check on (it sets kISkipProcessChk
    only), so that term is there only above the charm-hadron threshold, W >= M_n + 1.87 GeV,
    for a moved nucleon as for the spline. The scanner's nuclear fold tests the event limits
    itself and then switches the check off (kISkipKinematicChk), which also removes this
    threshold: it subtracts charm at every W. False reproduces the scanner, to validate the
    fold against it; it is not GENIE's event chain.

    With ``parts`` the result is (kernel, the density struck quark by struck quark, W edges(m) for
    integrating it): the interactions GENIE selects by spline."""
    tree, top, hadronizer = trees(p)
    pdg = MP if hit == 2212 else MN
    cache = kno_cached.build(top, hadronizer, probe_pdg=probe, hit_pdg=hit, current=current)
    in_event = constants if charm_threshold else constants._replace(lightest_charm_hadron_mass=constants.pion_mass)

    def density(er, m, w, q2):
        d = w * w - m * m + q2
        x, y = q2 / d, d / (2 * m * er)
        # The fold also evaluates states it then weights with zero (no allowed azimuth); the
        # model returns NaN outside 0 < x, y <= 1, so those are moved to a harmless point.
        inside = (d > 0) & (x > 0) & (x <= 1) & (y > 0) & (y <= 1)
        x, y = jnp.where(inside, x, 0.2), jnp.where(inside, y, 0.4)
        factor = kno_cached.evaluate(cache, top, er, x, y, nucleon_mass=pdg, current=current)
        total = jnp.zeros(())
        for quark in quarks:
            bare = dis_general.qpm_dxy(grid, tree, er, x, y, target=target, hit_pdg=hit, probe_pdg=probe, current=current,
                                       mass=m, lepton_mass=lepton_mass, nucleon_mass=pdg, hit_quark=quark,
                                       phase_space=in_event, **flags)
            total = total + jnp.maximum(0.0, bare * factor)
        return jnp.where(inside, total * w / (2 * m * m * er * er * y), 0.0)     # dx dy = W dW dQ2 / (2 m^2 E^2 y)

    wcut = jnp.asarray(top["Wcut"], jnp.float64)
    floor = constants.neutron_mass + constants.pion_mass
    start = floor + 0.001                                       # where GENIE's low-W spline starts
    # The low-W factor is a function of the W reconstructed with the PDG mass, Wo. For a nucleon
    # of off-shell mass m, Wo = c is the surface W^2 = m^2 + m (c^2 - M^2) / M.
    moving = jnp.stack([wcut, jnp.asarray(start)])
    helpers = jnp.asarray(W_GRID + (MN + constants.lightest_charm_hadron_mass, MP + constants.lightest_charm_hadron_mass))
    a = jnp.concatenate([jnp.ones_like(moving), jnp.zeros_like(helpers)])
    b = jnp.concatenate([(moving * moving - pdg * pdg) / pdg, jnp.zeros_like(helpers)])
    d0 = jnp.concatenate([jnp.zeros_like(moving), helpers * helpers])
    threshold_w = (constants.proton_mass + constants.neutron_mass) / 2 + constants.pion_mass
    boundaries = lambda q2: (a, b, d0)
    if current == Current.CC and not flags["charm_off"]:
        # The charm-producing quarks enter the CC structure functions where the Bodek-Yang
        # variable xi_w(x, Q2) is below Q2 / (Q2 + delta), delta = max((m + 1.87)^2 - m^2,
        # Charm-Mass^2): a jump of the density on a surface that moves with BY-A and BY-B.
        # Solved for x at fixed Q2 it is x = c r Q2 / (c^2 - r^2 Q2 M_p^2), with
        # r = Q2 / (Q2 + delta) and c = Q2 + BY-B - r BY-A; not a polynomial in m.
        by_a, by_b, charm_mass = (tree["structure"][key] for key in ("BY-A", "BY-B", "Charm-Mass"))
        hadron, proton = STRUCTURE.lightest_charm_hadron_mass, STRUCTURE.proton_mass

        def surfaces(q2):
            def at(m):
                delta = jnp.maximum(2 * hadron * m + hadron * hadron, charm_mass * charm_mass)
                r = q2 / (q2 + delta)
                c = q2 + by_b - r * by_a
                rest = c * c - r * r * q2 * proton * proton
                exists = (c > 0) & (rest > 0)
                switch = m * m + jnp.where(exists, rest, 1.0) / jnp.where(exists, c * r, 1.0) - q2
                return jnp.concatenate([a * m * m + b * m + d0, jnp.where(exists, switch, floor * floor)[None]])
            return at

        boundaries = surfaces
    kernel = inelastic_fold.Kernel(
        densities=(density,),
        minimum_energy=lambda m, w, q2: minimum_energy(m, w, q2, lepton_mass, threshold_w)[None],
        boundaries=boundaries,
        w_floor=floor, q2_floor=constants.weak_q2_min)
    if not parts:
        return kernel

    def components(er, m, w, q2):
        d = w * w - m * m + q2
        x, y = q2 / d, d / (2 * m * er)
        inside = (d > 0) & (x > 0) & (x <= 1) & (y > 0) & (y <= 1)
        x, y = jnp.where(inside, x, 0.2), jnp.where(inside, y, 0.4)
        factor = kno_cached.evaluate(cache, top, er, x, y, nucleon_mass=pdg, current=current)
        values = jnp.stack([jnp.maximum(0.0, factor * dis_general.qpm_dxy(
            grid, tree, er, x, y, target=target, hit_pdg=hit, probe_pdg=probe, current=current, mass=m, lepton_mass=lepton_mass,
            nucleon_mass=pdg, hit_quark=quark, phase_space=in_event, **flags)) for quark in quarks])
        return jnp.where(inside, values * w / (2 * m * m * er * er * y), 0.0)

    fixed = jnp.asarray(TABLE_GRID + (MN + constants.lightest_charm_hadron_mass, start))
    # the low-W factor steps at each multi-pion threshold of the W reconstructed with the PDG mass
    steps = jnp.concatenate([moving, constants.neutron_mass + jnp.arange(2, 18) * constants.pion_mass])

    def marks(m):
        moved = jnp.sqrt(jnp.maximum(m * m + m * (steps * steps - pdg * pdg) / pdg, 1e-30))
        return jnp.concatenate([moved, inelastic_fold.tie_to_moving(fixed, moved)])      # a fixed edge on Wcut moves with it

    return kernel, components, marks


CHARM_QUARKS = {+1: ((1, False), (1, True), (3, True)), -1: ((-1, True), (-3, True))}      # GENIE's charm interaction list


def charm_kernel(grid, p, *, target, hit, probe, lepton_mass, constants=phase.Constants(), parts=False):
    """genie::AivazisCharmPXSecLO as models.inelastic_fold takes it: d2sigma/dW dQ2 (GeV^-5, already
    times the number of struck nucleons) at the beam energy of the nucleon's rest frame, with the
    off-shell mass in the kinematics and the PDG mass in the scaling variable, and the weak event
    limits with the charm-hadron floor W >= M_n + 1.87 GeV inverted for the rest-frame energy.

    The floor is an event limit of a charm interaction, so the scanner's nuclear fold has it too
    (unlike the charm term inside ordinary CC DIS, see fold_kernel)."""
    pdg = MP if hit == 2212 else MN
    tree = {"charm": {key: p[key] for key in charm_dis.KEYS}, "pdf": {}}

    def density(er, m, w, q2):
        d = w * w - m * m + q2
        x, y = q2 / d, d / (2 * m * er)
        inside = (d > 0) & (x > 0) & (x <= 1) & (y > 0) & (y <= 1)
        x, y = jnp.where(inside, x, 0.2), jnp.where(inside, y, 0.4)
        value = charm_dis.aivazis_dxy(grid, tree, er, x, y, target=target, hit_pdg=hit, probe_pdg=probe, current=Current.CC,
                                      mass=m, lepton_mass=lepton_mass, nucleon_mass=pdg, pdf_model="GRV98LO",
                                      phase_space=constants)
        return jnp.where(inside, value * w / (2 * m * m * er * er * y), 0.0)     # dx dy = W dW dQ2 / (2 m^2 E^2 y)

    floor = constants.neutron_mass + constants.lightest_charm_hadron_mass
    threshold_w = (constants.proton_mass + constants.neutron_mass) / 2 + constants.lightest_charm_hadron_mass
    helpers = jnp.asarray(tuple(w for w in W_GRID if w > floor) + (MN + constants.lightest_charm_hadron_mass,
                                                                    MP + constants.lightest_charm_hadron_mass))
    zero = jnp.zeros_like(helpers)
    kernel = inelastic_fold.Kernel(
        densities=(density,),
        minimum_energy=lambda m, w, q2: minimum_energy(m, w, q2, lepton_mass, threshold_w)[None],
        boundaries=lambda q2: (zero, zero, helpers * helpers),
        w_floor=floor, q2_floor=constants.weak_q2_min)
    if not parts:
        return kernel

    def components(er, m, w, q2):
        d = w * w - m * m + q2
        x, y = q2 / d, d / (2 * m * er)
        inside = (d > 0) & (x > 0) & (x <= 1) & (y > 0) & (y <= 1)
        x, y = jnp.where(inside, x, 0.2), jnp.where(inside, y, 0.4)
        values = jnp.stack([charm_dis.aivazis_dxy(
            grid, tree, er, x, y, target=target, hit_pdg=hit, probe_pdg=probe, current=Current.CC, mass=m, lepton_mass=lepton_mass,
            nucleon_mass=pdg, pdf_model="GRV98LO", hit_quark=quark, phase_space=constants)
            for quark in CHARM_QUARKS[1 if probe > 0 else -1]])
        return jnp.where(inside, values * w / (2 * m * m * er * er * y), 0.0)

    return kernel, components, jnp.asarray(tuple(w for w in TABLE_GRID if w > floor))


def charm_spectrum(tune, generator, probe, target, *, lepton_mass, nucleons, inputs, pdf_root, accuracy, scanner=None,
                   totals=None):
    """(raw spectrum function, event spectrum function, notes) for DIS-CC-CHARM built by tunes.channels.dis.

    ``inputs(parameters)`` returns {Charm-Mass, CKM-Vcd, CKM-Vcs}; ``nucleons`` is (Z, N).
    ``scanner`` selects the scanner's nuclear fold of a correlated gas (fold_local_fgm.species).
    ``totals(parameters, energy)`` gives the total of each struck species; with it a nucleus also gets
    the spectrum in GENIE's event convention, each struck quark normalised state by state."""
    z, n = nucleons
    a = z + n
    path = pdf_root / PDF_FILE
    if not path.is_file():
        return None, None, (f"No spectrum: PDF grid {path} not found.",)
    try:
        nuclear, notes = fold_local_fgm.species(tune, generator, target, order=8 if accuracy >= 1e-3 else 12,
                                                scanner=scanner) if a > 1 else (None, (
            "Spectrum on a free nucleon: the density times the Jacobian 2 M p p' / W from (W, Q2) to (E', cos).",))
    except Unsupported as error:
        return None, None, (f"No spectrum: {error}",)
    grid = grv98.prepare(grv98.load(path))
    shells = nuclear is not None and any(isinstance(one, inelastic_fold.Shells) for one in nuclear.values())
    rule = inelastic_fold.weak_rule(accuracy, shells)
    nodes = event_fold.X_NODES_GROUPED if isinstance(rule, inelastic_fold.Grouped) else None   # event table W nodes
    pieces = []
    for hit, count in ((2212, z), (2112, n)):
        if count:
            pieces.append((hit, Target(target, a, z) if a > 1 else Target(hit, 1, 1 if hit == 2212 else 0, "nucleon")))

    def one(p, energy, eprime, cosine):
        inside = (eprime > lepton_mass) & (eprime < energy) & (jnp.abs(cosine) < 1)
        lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime, 0.5 * (energy + lepton_mass)), jnp.where(inside, cosine, 0.0),
                                 0.0, lepton_mass)
        total = jnp.zeros(())
        for hit, nucleus in pieces:
            kernel = charm_kernel(grid, p, target=nucleus, hit=hit, probe=probe, lepton_mass=lepton_mass)
            if nuclear is None:
                total = total + inelastic_fold.at_rest(1.0, MP if hit == 2212 else MN, lab, kernel)[0]
            else:
                # the model already counts the struck nucleons of the nucleus
                total = total + inelastic_fold.spectrum(inelastic_fold.recount(nuclear[hit != 2212], 1.0), lab, kernel, rule)[0]
        return jnp.where(inside, total, 0.0)

    points = jax.jit(lambda p, energy, eprime, cosine: jax.lax.map(lambda x: one(p, energy, x[0], x[1]), (eprime, cosine)))

    def spectrum_function(parameters, energy, eprime, cosine):
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(inputs(parameters), jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    if nuclear is not None:
        notes = tuple(notes) + ("Spectrum: the charm-hadron threshold W >= M_n + 1.87 GeV is an event limit on the moved "
                                "nucleon, in GENIE's DIS kinematics generator and in the scanner's fold alike.",)
    if nuclear is None or totals is None:
        return spectrum_function, None, tuple(notes)

    limits = event_fold.weak_limits(lepton_mass, phase.Constants().weak_q2_min)
    bounds = {flag: event_fold.mass_range(one_species) for flag, one_species in nuclear.items()}

    def event_run(p, rates, energy, eprime, cosine):
        kernels = []
        for index, (hit, nucleus) in enumerate(pieces):
            raw, components, marks = charm_kernel(grid, p, target=nucleus, hit=hit, probe=probe, lepton_mass=lepton_mass, parts=True)
            table = event_fold.table(components, raw, limits, energy, 0.0, bounds[hit != 2212], edges=lambda m: marks, count=nodes)
            rest = event_fold.state_totals(components, raw, limits, energy, MP if hit == 2212 else MN, marks)
            whole = jnp.sum(rest)
            # the spline of a struck quark: the species' total shared as for a nucleon at rest
            share = jnp.where(whole > 0, rates[index] * rest / jnp.where(whole > 0, whole, 1.0), 0.0)
            kernels.append(event_fold.kernel(raw, components, limits, table, share))

        def at(eprime_value, cosine_value):
            inside = (eprime_value > lepton_mass) & (eprime_value < energy) & (jnp.abs(cosine_value) < 1)
            lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime_value, 0.5 * (energy + lepton_mass)),
                                     jnp.where(inside, cosine_value, 0.0), 0.0, lepton_mass)
            total = jnp.zeros(())
            for (hit, _), kernel in zip(pieces, kernels):
                total = total + inelastic_fold.spectrum(inelastic_fold.recount(nuclear[hit != 2212], 1.0), lab, kernel, rule)[0]
            return jnp.where(inside, total, 0.0)

        return jax.lax.map(lambda x: at(x[0], x[1]), (eprime, cosine))

    event_points = jax.jit(event_run)

    def event_function(parameters, energy, eprime, cosine):
        energy = jnp.asarray(energy, jnp.float64)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return event_points(inputs(parameters), totals(parameters, energy), energy, eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    return spectrum_function, event_function, tuple(notes) + (EVENT_NOTE,)


def spectrum(tune, generator, probe, target, *, current, lepton_mass, quarks, nucleons, flat, selections, inputs, pdf_root,
             accuracy, charm_threshold=True, scanner=None, totals=None):
    """(raw spectrum function, event spectrum function, notes) for the channel built by tunes.channels.dis.
    ``totals(parameters, energy)`` gives, for each struck species, the total of each struck quark (the
    splines GENIE selects with); with it a nucleus also gets the spectrum in GENIE's event convention.

    ``inputs(parameters)`` returns the flat parameter dictionary of the total;
    ``nucleons`` is (Z, N) of the target. ``charm_threshold`` False is the
    scanner's nuclear fold (see fold_kernel); a free nucleon always has the
    threshold, in GENIE and in the scanner. ``scanner`` selects the scanner's
    nuclear fold of a correlated gas (fold_local_fgm.species).
    """
    z, n = nucleons
    a = z + n
    if not selections.get("UseCache", True):
        return None, None, ("No spectrum: UseCache is false; the fold is built with GENIE's cached low-W spline.",)
    path = pdf_root / PDF_FILE
    if not path.is_file():
        return None, None, (f"No spectrum: PDF grid {path} not found.",)
    try:
        nuclear, notes = fold_local_fgm.species(tune, generator, target, order=8 if accuracy >= 1e-3 else 12,
                                                scanner=scanner) if a > 1 else (None, (
            "Spectrum on a free nucleon: the density times the Jacobian 2 M p p' / W from (W, Q2) to (E', cos).",))
    except Unsupported as error:
        return None, None, (f"No spectrum: {error}",)
    grid = grv98.prepare(grv98.load(path))
    flags = dict(model="BY", pdf_model="BYPDF", charm_pdf_model="GRV98LO", include_r=bool(flat["IncludeR"]),
                 include_nuclear=bool(flat["IncludeNuclMod"]), use2016=bool(flat["Use2016Corrections"]),
                 charm_off=bool(flat.get("Charm-Prod-Off", False)),
                 assume_free_nucleon=False, no_nuclear_correction=a == 1)
    # A state summed over vertex radii takes one momentum node per 1 MeV bin (two in the fine rule).
    shells = nuclear is not None and any(isinstance(one, inelastic_fold.Shells) for one in nuclear.values())
    rule = inelastic_fold.weak_rule(accuracy, shells)
    nodes = event_fold.X_NODES_GROUPED if isinstance(rule, inelastic_fold.Grouped) else None   # event table W nodes
    pieces = []
    for hit, count in ((2212, z), (2112, n)):
        if count:
            nucleus = Target(target, a, z) if a > 1 else Target(hit, 1, 1 if hit == 2212 else 0, "nucleon")
            pieces.append((hit, nucleus))

    def one(p, energy, eprime, cosine):
        inside = (eprime > lepton_mass) & (eprime < energy) & (jnp.abs(cosine) < 1)
        lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime, 0.5 * (energy + lepton_mass)), jnp.where(inside, cosine, 0.0),
                                 0.0, lepton_mass)
        total = jnp.zeros(())
        for hit, nucleus in pieces:
            kernel = fold_kernel(grid, p, target=nucleus, hit=hit, probe=probe, current=current, lepton_mass=lepton_mass,
                                 quarks=quarks, flags=flags, charm_threshold=charm_threshold or nuclear is None)
            if nuclear is None:
                total = total + inelastic_fold.at_rest(1.0, MP if hit == 2212 else MN, lab, kernel)[0]
            else:
                # the model already counts the struck nucleons of the nucleus
                total = total + inelastic_fold.spectrum(inelastic_fold.recount(nuclear[hit != 2212], 1.0), lab, kernel, rule)[0]
        return jnp.where(inside, total, 0.0)

    points = jax.jit(lambda p, energy, eprime, cosine: jax.lax.map(lambda x: one(p, energy, x[0], x[1]), (eprime, cosine)))

    def spectrum_function(parameters, energy, eprime, cosine):
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(inputs(parameters), jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    notes = tuple(notes) + (
        "Spectrum: as in a GENIE event, the structure functions carry the nuclear modification on a nucleus and "
        "the low-W factor is the cached 300-knot spline; the total has neither (free nucleons, exact factor).",)
    if current == Current.CC and nuclear is not None:
        notes += ((
            "Spectrum: the charm cross section subtracted from CC DIS has its hadronic threshold (W >= M_n + 1.87 GeV), "
            "as in GENIE's DIS kinematics generator. The scanner's nuclear fold drops that threshold (it switches the "
            "model's kinematic check off) and is lower below it, by 3.5% at W = 2.4 GeV for muon neutrinos of 3 GeV on "
            "carbon; tunes.channels.dis.build_scanner_fold gives that variant for comparisons with the scanner."
            if charm_threshold else
            "Spectrum in the scanner's convention, for validation only: charm is subtracted from CC DIS at every W, "
            "without the hadronic threshold that GENIE's DIS kinematics generator keeps."),)
    if nuclear is None or totals is None:
        return spectrum_function, None, notes

    limits = event_fold.weak_limits(lepton_mass, phase.Constants().weak_q2_min)
    bounds = {flag: event_fold.mass_range(one_species) for flag, one_species in nuclear.items()}

    def event_run(p, rates, energy, eprime, cosine):
        kernels = []
        for index, (hit, nucleus) in enumerate(pieces):
            raw, components, marks = fold_kernel(grid, p, target=nucleus, hit=hit, probe=probe, current=current,
                                                 lepton_mass=lepton_mass, quarks=quarks, flags=flags,
                                                 charm_threshold=charm_threshold, parts=True)
            table = event_fold.table(components, raw, limits, energy, 0.0, bounds[hit != 2212], edges=marks, count=nodes)
            kernels.append(event_fold.kernel(raw, components, limits, table, rates[index]))

        def at(eprime_value, cosine_value):
            inside = (eprime_value > lepton_mass) & (eprime_value < energy) & (jnp.abs(cosine_value) < 1)
            lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime_value, 0.5 * (energy + lepton_mass)),
                                     jnp.where(inside, cosine_value, 0.0), 0.0, lepton_mass)
            total = jnp.zeros(())
            for (hit, _), kernel in zip(pieces, kernels):
                total = total + inelastic_fold.spectrum(inelastic_fold.recount(nuclear[hit != 2212], 1.0), lab, kernel, rule)[0]
            return jnp.where(inside, total, 0.0)

        return jax.lax.map(lambda x: at(x[0], x[1]), (eprime, cosine))

    event_points = jax.jit(event_run)

    def event_function(parameters, energy, eprime, cosine):
        energy = jnp.asarray(energy, jnp.float64)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return event_points(inputs(parameters), totals(parameters, energy), energy, eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    return spectrum_function, event_function, notes + (EVENT_NOTE,)
