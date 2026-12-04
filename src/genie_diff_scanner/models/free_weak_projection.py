"""Exact stationary two-body push-forwards of a selected free CCQE contraction.

The outgoing energy and lab angle live on a one-dimensional curve. Rectangles
are integrated along that curve, including both massive-lepton angular branches;
there is no ordinary two-dimensional outgoing-lepton density.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import free_weak_com as com, free_weak as weak


def energy_from_q2(energy, q2, mi, mf):
    return energy + (mi*mi-mf*mf-q2)/(2*mi)


def q2_from_energy(energy, outgoing, mi, mf):
    return 2*mi*(energy-outgoing)+mi*mi-mf*mf


def lab_cosine(energy, outgoing, mi, mf, ml):
    q2 = q2_from_energy(energy, outgoing, mi, mf)
    momentum = com._positive_sqrt(outgoing*outgoing-ml*ml)
    return (2*energy*outgoing-q2-ml*ml)/(2*energy*jnp.where(momentum > 0, momentum, 1.))


def energy_density(parameters, energy, outgoing, *, probe_pdg, hit_pdg, historical=False, **options):
    """dσ/dEprime, GeV^-3 per free nucleon, including the full azimuth."""
    mi, mf, ml = com._masses(probe_pdg, hit_pdg, options.get('initial_mass'),
                             options.get('final_mass'), options.get('lepton_mass'))
    energy, outgoing = jnp.asarray(energy), jnp.asarray(outgoing)
    transfer = q2_from_energy(energy, outgoing, mi, mf)
    contraction = weak.llewellyn_smith_cc if historical else com.full_dq2
    density = contraction(parameters, energy, jnp.maximum(transfer, 0.),
                           probe_pdg=probe_pdg, hit_pdg=hit_pdg, **options)
    # Keep malformed underlying inputs visible even in an empty physical region.
    value = jnp.where(jnp.isfinite(density),
                      jnp.where((outgoing >= ml) & (transfer >= 0), 2*mi*density, 0.), density)
    return jnp.where(jnp.isfinite(outgoing) & (outgoing >= 0), value, jnp.nan)


class EnergyPanels(NamedTuple):
    edges: object
    active: object
    valid: object
    angle_fold_tie: object


def energy_panels(energy, lower, upper, cosine_lower, cosine_upper, mi, mf, ml, q2_min):
    """Preimage of an energy/angle rectangle in outgoing energy.

    With a=(E+mi)/E and b=(2miE+mi²-mf²+ml²)/(2E), the lab cosine is
    (a*u-b)/sqrt(u²-ml²). Each cut has at most two roots. The unsquared sign
    condition rejects spurious roots, including the duplicate at cosine zero.
    Every live endpoint stays differentiable inside its topology cell.
    """
    energy, lower, upper, cosine_lower, cosine_upper = map(
        jnp.asarray, (energy, lower, upper, cosine_lower, cosine_upper))
    valid = (jnp.isfinite(energy) & (energy > 0) & jnp.isfinite(lower) &
             jnp.isfinite(upper) & (lower >= 0) & (lower <= upper) &
             jnp.isfinite(cosine_lower) & jnp.isfinite(cosine_upper) &
             (cosine_lower >= -1) & (cosine_upper <= 1) & (cosine_lower <= cosine_upper))
    e = jnp.where(jnp.isfinite(energy) & (energy > 0), energy, 1.)
    lowq, highq, above = com.weak_q2_limits(e, mi, mf, ml, q2_min=q2_min)
    lo = jnp.maximum(jnp.where(jnp.isfinite(lower), lower, 0.), energy_from_q2(e, highq, mi, mf))
    hi = jnp.minimum(jnp.where(jnp.isfinite(upper), upper, 0.), energy_from_q2(e, lowq, mi, mf))
    hi = jnp.where(above, jnp.maximum(lo, hi), lo)
    a = (e+mi)/e
    b = (2*mi*e+mi*mi-mf*mf+ml*ml)/(2*e)
    roots = []
    fold = jnp.asarray(False)
    for cosine in (cosine_lower, cosine_upper):
        c = jnp.where(jnp.isfinite(cosine) & (jnp.abs(cosine) <= 1), cosine, 0.)
        denominator = a*a-c*c
        discriminant = b*b-denominator*ml*ml
        radical = com._positive_sqrt(discriminant)
        # Signed c keeps the regular branch differentiable through c=0.
        first = (a*b+c*radical)/denominator
        second = (b*b+c*c*ml*ml)/jnp.where(a*b+c*radical != 0, a*b+c*radical, 1.)
        for root, sign_factor in ((first, b*c+a*radical), (second, b*c-a*radical)):
            # The physical two-body curve already lies in [-1, 1]. Endpoint
            # cuts add no internal split and can otherwise create roundoff slivers.
            accepted = (jnp.abs(c) < 1) & (discriminant >= 0) & (sign_factor >= 0) & (root > ml)
            roots.append(jnp.clip(jnp.where(accepted, root, lo), lo, hi))
            fold = fold | (accepted & (discriminant == 0) & (root >= lo) & (root <= hi))
    edges = jnp.sort(jnp.stack((lo, hi, *roots)))
    midpoint = (edges[:-1]+edges[1:])/2
    cosine = lab_cosine(e, midpoint, mi, mf, ml)
    active = (above & (cosine_lower < cosine_upper) & (edges[1:] > edges[:-1]) & (midpoint > ml) &
              ((cosine_lower == -1) | (cosine >= cosine_lower)) &
              ((cosine_upper == 1) | (cosine <= cosine_upper)))
    return EnergyPanels(edges, active, valid, fold)


def energy_angle_bin(parameters, energy, lower, upper, *, cosine_lower=-1.,
                     cosine_upper=1., probe_pdg, hit_pdg, order=64, historical=False, **options):
    """Integrated energy/angle rectangle, GeV^-2 per free nucleon.

    Full azimuth is included. This is an integral, not a bin average. An empty
    or zero-width valid rectangle is a physical zero; reversed bounds are invalid.
    """
    mi, mf, ml = com._masses(probe_pdg, hit_pdg, options.get('initial_mass'),
                             options.get('final_mass'), options.get('lepton_mass'))
    panels = energy_panels(energy, lower, upper, cosine_lower, cosine_upper, mi, mf, ml,
                           options.get('q2_min', com.NATIVE_Q2_MIN))

    def piece(lo, hi, active):
        # Inactive panels use zero width inside the physical support. The
        # underlying total still validates every physics parameter.
        qlow = q2_from_energy(energy, hi, mi, mf)
        qhigh = q2_from_energy(energy, lo, mi, mf)
        upper_q2 = jnp.where(active, qhigh, qlow)
        if historical:
            return weak.q2_integral('LlewellynSmithCC', parameters, energy,
                probe_pdg=probe_pdg, hit_pdg=hit_pdg, order=order,
                q2_lower=qlow, q2_upper=upper_q2, **options)
        return com.com_total(parameters, energy, probe_pdg=probe_pdg, hit_pdg=hit_pdg,
                             order=order, q2_lower=qlow, q2_upper=upper_q2, **options)

    values = jax.vmap(piece)(panels.edges[:-1], panels.edges[1:], panels.active)
    return jnp.where(panels.valid, jnp.sum(values), jnp.nan)
