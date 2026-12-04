"""Lepton spectrum of weak resonance production (RES-CC, RES-NC) with Berger-Sehgal or Rein-Sehgal.

On a nucleus GENIE moves the struck nucleon before it samples W and Q2, so the
spectrum is the free-nucleon density folded over the nuclear state
(``models.inelastic_fold``, docs/SPECTRA.md); on a free nucleon it is the
density times the Jacobian from (W, Q2) to (E', cos). The density is the kernel
of the total, ``models.res_bskln.raw`` or ``models.res_weak._raw``, evaluated at
the beam energy in the nucleon's rest frame; GENIE's amplitudes take the
nucleon's PDG mass there, while the event's W and Q2 limits take the off-shell
one. With UsePauliBlockingForRES the density carries GENIE's analytic factor,
a function of W and Q2 at the tabulated Fermi momentum, as its XSec applies it
to a moved nucleon.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ...models import event_fold, inelastic_fold, res_bskln as bs, res_em, res_nuclear
from ...models import res_weak as rs
from ...models.free_weak import LEPTON_MASSES
from ..api import Unsupported
from . import fold_local_fgm

# The grouped fold's window of W panels by beam energy (GeV): (up to, panels). numu on C12, G18_10a: 64 panels
# suffice to 3.5 GeV and not from 3.9 GeV (backward muons of a few hundred MeV), 128 to 5 GeV.
RES_WINDOWS = ((3.0, 64), (6.0, 128), (np.inf, 256))

PROTON = 2212
EVENT_NOTE = ("Spectrum: GENIE's event convention (models.event_fold). GENIE picks each resonance on a proton or a neutron by its spline and then samples "
              "W, Q2 for the moved nucleon, so every nuclear state gives one event: the density of each one is divided "
              "by its integral over the state's W, Q2 limits and multiplied by its spline. spectrum_raw is the state "
              "average itself, in which a state counts by its cross section.")


def minimum_energy(m, w, q2, lepton_mass, threshold_w):
    """Smallest beam energy in the rest frame of a nucleon of (off-shell) mass m at
    which GENIE's weak W, Q2 limits admit the point: its Q2 range at that W
    (kinematics::InelQ2Lim_W, a massless probe and an outgoing lepton of mass
    ``lepton_mass``), its W range, and the interaction threshold for a hadronic
    system of mass ``threshold_w``."""
    k = q2 + lepton_mass * lepton_mass
    nu = (w * w - m * m + q2) / (2 * m)
    by_q2 = k * (nu + jnp.sqrt(nu * nu + q2)) / (2 * q2)
    by_w = ((w + lepton_mass + 1e-6) ** 2 - m * m) / (2 * m)
    threshold = jnp.maximum(0.0, ((threshold_w + lepton_mass) ** 2 - m * m) / (2 * m))
    return jnp.maximum(jnp.maximum(by_q2, by_w), threshold)


def fold_kernel(p, counts, constants, profile, current, probe, hit, resonances, *, family="BSKLN", tau=None, fermi=None,
                charged_pion_mass=0.13957018, parts=False):
    """The weak resonance model as models.inelastic_fold takes it: the density
    summed over the resonance list (GeV^-5), the weak event limits inverted
    for the rest-frame energy, and the W values where the density is cut
    (Wcut, the Breit-Wigner normalisation caps) or peaks.

    ``family`` is "BSKLN" (Berger-Sehgal) or "RS" (Rein-Sehgal, with NEUGEN's
    nu_tau factor ``tau``); ``fermi`` is the Fermi momentum of the struck
    species when Pauli blocking is on, else None. With ``parts`` the result is
    (kernel, the density resonance by resonance, the W edges for integrating it)."""
    c = constants
    lepton_mass = LEPTON_MASSES[abs(probe)] if current == "CC" else 0.0
    norms = {r: rs.normalization(p, c, r, counts[r]) for r in resonances}
    pdg_mass = c.proton_mass if hit == PROTON else c.neutron_mass

    def density(er, m, w, q2):
        total = jnp.zeros(())
        for r in resonances:
            if family == "RS":
                total = total + rs._raw(p, c, er, w, q2, current=current, probe=probe, hit=hit, resonance=r, norm=norms[r],
                                        tau_table=tau)
            else:
                total = total + bs.raw(p, c, er, w, q2, current=current, probe=probe, hit=hit, resonance=r, norm=norms[r],
                                       profile=profile)
        if fermi is not None:
            total = total * res_nuclear.pauli_factor(w, q2, fermi, family=family, nucleon_mass=pdg_mass,
                                                     pion_mass=charged_pion_mass).value
        return total

    wcut = jnp.asarray(p["Wcut"], jnp.float64)
    floor = c.neutron_mass + c.photon_test + c.small_number
    hard = [jnp.asarray(floor), wcut, jnp.asarray((c.proton_mass + c.neutron_mass) / 2 + c.neutral_pion_mass)]
    if fermi is not None:
        hard.append(jnp.asarray(pdg_mass + charged_pion_mass))        # the Pauli factor jumps at the charged-pion threshold
    hard = jnp.stack(hard)
    level = jnp.asarray([res_em.INDEX[r] for r in resonances])
    widths = jnp.stack([jnp.asarray(p[key], jnp.float64) for key in rs.WIDTH_KEYS])
    poles = jnp.asarray([c.masses[r] for r in resonances])
    half = jnp.asarray([c.widths[r] for r in resonances]) / 2
    caps = poles + jnp.minimum(widths[level], widths[1]) * 2 * half
    # Edges at each pole and half a width to either side keep six nodes per panel accurate
    # across a peak. One that falls on Wcut or on a cap must move with it, or part of the
    # derivative with respect to that limit is lost: several tunes put Wcut on the 1.7 GeV
    # poles, and with the usual MaxNWidth values the Delta's cap is on them too (1.232 + 4
    # widths) and P11(1710)'s on the pole of P31(1910).
    helpers = jnp.concatenate([poles, poles - half, poles + half])
    helpers = inelastic_fold.tie_to_moving(helpers, jnp.concatenate([wcut[None], caps]))
    squares = jnp.concatenate([hard, caps, helpers]) ** 2
    zero = jnp.zeros_like(squares)
    threshold_w = (c.proton_mass + c.neutron_mass) / 2 + c.photon_test
    kernel = inelastic_fold.Kernel(
        densities=(density,),
        minimum_energy=lambda m, w, q2: minimum_energy(m, w, q2, lepton_mass, threshold_w)[None],
        boundaries=lambda q2: (zero, zero, squares),
        w_floor=floor, q2_floor=c.q2_min)
    if not parts:
        return kernel

    def components(er, m, w, q2):
        """The same density, one value per resonance: the interactions GENIE selects by spline."""
        if family == "RS":
            values = [rs._raw(p, c, er, w, q2, current=current, probe=probe, hit=hit, resonance=r, norm=norms[r], tau_table=tau)
                      for r in resonances]
        else:
            values = [bs.raw(p, c, er, w, q2, current=current, probe=probe, hit=hit, resonance=r, norm=norms[r], profile=profile)
                      for r in resonances]
        values = jnp.stack(values)
        if fermi is not None:
            values = values * res_nuclear.pauli_factor(w, q2, fermi, family=family, nucleon_mass=pdg_mass,
                                                       pion_mass=charged_pion_mass).value
        return values

    # a pole on Wcut or on a cap moves with it, as in the fold
    return kernel, components, jnp.concatenate([hard, caps, inelastic_fold.tie_to_moving(poles, jnp.concatenate([wcut[None], caps]))])


def spectrum(tune, generator, probe, target, *, current, species, profile, constants, inputs, accuracy, scanner=None,
             family="BSKLN", tau=None, totals=None):
    """(raw spectrum function, event spectrum function, notes) for the channel built by tunes.channels.res.

    ``species`` lists (struck nucleon PDG, count, resonances); ``inputs(parameters)``
    returns the kernel's parameter dictionary, its normalisation counts and the
    Fermi momenta (proton, neutron) of Pauli blocking, or None without it.
    ``scanner`` selects the scanner's nuclear fold of a correlated gas
    (fold_local_fgm.species), for comparisons with the scanner only.
    ``totals(parameters, energy)`` gives the total of each struck species: with it a
    nucleus also gets the spectrum in GENIE's event convention (models.event_fold),
    each resonance normalised state by state; on a free nucleon the two coincide.
    """
    a = sum(count for _, count, _ in species) if target not in (1000010010, 1000000010) else 1
    try:
        nuclear, notes = fold_local_fgm.species(tune, generator, target, order=8 if accuracy >= 1e-3 else 12,
                                                scanner=scanner) if a > 1 else (None, (
            "Spectrum on a free nucleon: the density times the Jacobian 2 M p p' / W from (W, Q2) to (E', cos).",))
    except Unsupported as error:
        return None, None, (f"No spectrum: {error}",)
    lepton_mass = LEPTON_MASSES[abs(probe)] if current == "CC" else 0.0
    # A state summed over vertex radii takes one momentum node per 1 MeV bin (two in the fine rule).
    shells = nuclear is not None and any(isinstance(one, inelastic_fold.Shells) for one in nuclear.values())
    # The grouped fold (accuracy 1e-2) integrates a window of W panels per momentum node. A nucleon reaches more of
    # the resonances' poles and caps as q grows: the window grows with the beam energy, one program per size.
    grouped = isinstance(inelastic_fold.weak_rule(accuracy, shells), inelastic_fold.Grouped)
    compiled = {}

    def window(energy):
        if not grouped:
            return 0
        try:
            value = float(energy)
        except (TypeError, jax.errors.ConcretizationTypeError):
            value = np.inf                      # a traced energy: the largest window
        return next(size for top, size in RES_WINDOWS if value <= top)

    def points(counts, panels):
        # The Simpson node counts of the normalisation are static: one program per set of counts.
        rule = inelastic_fold.weak_rule(accuracy, shells, panels=panels or 32)
        if (counts, panels) not in compiled:
            def one(p, fermi, energy, eprime, cosine):
                inside = (eprime > lepton_mass) & (eprime < energy) & (jnp.abs(cosine) < 1)
                lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime, 0.5 * (energy + lepton_mass)),
                                         jnp.where(inside, cosine, 0.0), 0.0, lepton_mass)
                total = jnp.zeros(())
                for hit, count, resonances in species:
                    kernel = fold_kernel(p, counts, constants, profile, current, probe, hit, resonances, family=family, tau=tau,
                                         fermi=None if fermi is None else fermi[int(hit != PROTON)])
                    if nuclear is None:
                        mass = constants.proton_mass if hit == PROTON else constants.neutron_mass
                        total = total + inelastic_fold.at_rest(count, mass, lab, kernel)[0]
                    else:
                        total = total + inelastic_fold.spectrum(nuclear[hit != PROTON], lab, kernel, rule)[0]
                return jnp.where(inside, total, 0.0)

            # setdefault: threads that ask for a new program together share one (FluxAveragedBins threads)
            compiled.setdefault((counts, panels), jax.jit(lambda p, fermi, energy, eprime, cosine: jax.lax.map(
                lambda x: one(p, fermi, energy, x[0], x[1]), (eprime, cosine))))
        return compiled[(counts, panels)]

    def spectrum_function(parameters, energy, eprime, cosine):
        p, counts, fermi = inputs(parameters)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(counts, window(energy))(p, fermi, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    if nuclear is None or totals is None:
        return spectrum_function, None, tuple(notes)

    # GENIE's event convention: each resonance divided by its own integral over the state's limits.
    limits = event_fold.weak_limits(lepton_mass, constants.q2_min)
    bounds = {flag: event_fold.mass_range(one) for flag, one in nuclear.items()}
    compiled_event = {}

    def event_points(counts, panels):
        rule = inelastic_fold.weak_rule(accuracy, shells, panels=panels or 32)
        nodes = event_fold.X_NODES_GROUPED if isinstance(rule, inelastic_fold.Grouped) else None
        if (counts, panels) not in compiled_event:
            def run(p, fermi, rates, energy, eprime, cosine):
                kernels = []
                for index, (hit, _, resonances) in enumerate(species):
                    raw, components, marks = fold_kernel(
                        p, counts, constants, profile, current, probe, hit, resonances, family=family, tau=tau,
                        fermi=None if fermi is None else fermi[int(hit != PROTON)], parts=True)
                    table = event_fold.table(components, raw, limits, energy, 0.0, bounds[hit != PROTON], edges=lambda m: marks,
                                             count=nodes)
                    mass = constants.proton_mass if hit == PROTON else constants.neutron_mass
                    rest = event_fold.state_totals(components, raw, limits, energy, mass, marks)
                    whole = jnp.sum(rest)
                    # the spline of a resonance: the species' total shared as for a nucleon at rest
                    share = jnp.where(whole > 0, rates[index] * rest / jnp.where(whole > 0, whole, 1.0), 0.0)
                    kernels.append(event_fold.kernel(raw, components, limits, table, share))

                def one(eprime_value, cosine_value):
                    inside = (eprime_value > lepton_mass) & (eprime_value < energy) & (jnp.abs(cosine_value) < 1)
                    lab = inelastic_fold.Lab(energy, jnp.where(inside, eprime_value, 0.5 * (energy + lepton_mass)),
                                             jnp.where(inside, cosine_value, 0.0), 0.0, lepton_mass)
                    total = jnp.zeros(())
                    for (hit, _, _), kernel in zip(species, kernels):
                        # the rates count the struck nucleons
                        total = total + inelastic_fold.spectrum(inelastic_fold.recount(nuclear[hit != PROTON], 1.0), lab, kernel, rule)[0]
                    return jnp.where(inside, total, 0.0)

                return jax.lax.map(lambda x: one(x[0], x[1]), (eprime, cosine))

            compiled_event.setdefault((counts, panels), jax.jit(run))
        return compiled_event[(counts, panels)]

    def event_function(parameters, energy, eprime, cosine):
        p, counts, fermi = inputs(parameters)
        panels = window(energy)
        energy = jnp.asarray(energy, jnp.float64)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return event_points(counts, panels)(p, fermi, totals(parameters, energy), energy, eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    notes = tuple(notes) + (EVENT_NOTE,)
    return spectrum_function, event_function, notes
