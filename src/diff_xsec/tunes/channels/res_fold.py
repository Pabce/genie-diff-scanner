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

from ...models import inelastic_fold, res_bskln as bs, res_em, res_nuclear
from ...models import res_weak as rs
from ...models.free_weak import LEPTON_MASSES
from ..api import Unsupported
from . import fold_local_fgm

PROTON = 2212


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
                charged_pion_mass=0.13957018):
    """The weak resonance model as models.inelastic_fold takes it: the density
    summed over the resonance list (GeV^-5), the weak event limits inverted
    for the rest-frame energy, and the W values where the density is cut
    (Wcut, the Breit-Wigner normalisation caps) or peaks.

    ``family`` is "BSKLN" (Berger-Sehgal) or "RS" (Rein-Sehgal, with NEUGEN's
    nu_tau factor ``tau``); ``fermi`` is the Fermi momentum of the struck
    species when Pauli blocking is on, else None."""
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
    return inelastic_fold.Kernel(
        densities=(density,),
        minimum_energy=lambda m, w, q2: minimum_energy(m, w, q2, lepton_mass, threshold_w)[None],
        boundaries=lambda q2: (zero, zero, squares),
        w_floor=floor, q2_floor=c.q2_min)


def spectrum(tune, generator, probe, target, *, current, species, profile, constants, inputs, accuracy, scanner=None,
             family="BSKLN", tau=None):
    """(spectrum function, notes) for the channel built by tunes.channels.res.

    ``species`` lists (struck nucleon PDG, count, resonances); ``inputs(parameters)``
    returns the kernel's parameter dictionary, its normalisation counts and the
    Fermi momenta (proton, neutron) of Pauli blocking, or None without it.
    ``scanner`` selects the scanner's nuclear fold of a correlated gas
    (fold_local_fgm.species), for comparisons with the scanner only.
    """
    a = sum(count for _, count, _ in species) if target not in (1000010010, 1000000010) else 1
    try:
        nuclear, notes = fold_local_fgm.species(tune, generator, target, order=8 if accuracy >= 1e-3 else 12,
                                                scanner=scanner) if a > 1 else (None, (
            "Spectrum on a free nucleon: the density times the Jacobian 2 M p p' / W from (W, Q2) to (E', cos).",))
    except Unsupported as error:
        return None, (f"No spectrum: {error}",)
    lepton_mass = LEPTON_MASSES[abs(probe)] if current == "CC" else 0.0
    # A state summed over vertex radii takes one momentum node per 1 MeV bin (two in the fine rule).
    shells = nuclear is not None and any(isinstance(one, inelastic_fold.Shells) for one in nuclear.values())
    rule = inelastic_fold.rules(*((1 if shells else 2, 6, 6) if accuracy >= 1e-3 else (2 if shells else 4, 10, 8)))
    compiled = {}

    def points(counts):
        # The Simpson node counts of the normalisation are static: one program per set of counts.
        if counts not in compiled:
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

            compiled[counts] = jax.jit(lambda p, fermi, energy, eprime, cosine: jax.lax.map(
                lambda x: one(p, fermi, energy, x[0], x[1]), (eprime, cosine)))
        return compiled[counts]

    def spectrum_function(parameters, energy, eprime, cosine):
        p, counts, fermi = inputs(parameters)
        eprime, cosine = jnp.broadcast_arrays(jnp.asarray(eprime, jnp.float64), jnp.asarray(cosine, jnp.float64))
        return points(counts)(p, fermi, jnp.asarray(energy, jnp.float64), eprime.ravel(), cosine.ravel()).reshape(eprime.shape)

    return spectrum_function, tuple(notes)
