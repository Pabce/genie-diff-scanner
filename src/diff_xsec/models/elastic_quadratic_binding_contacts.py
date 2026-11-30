"""Outgoing recoil contacts for the native constant-removal binding law."""

import jax
import jax.numpy as jnp

from .elastic_outgoing import _positive_root
from .elastic_polynomial_binding_contacts import _physical_roots


def _bisect(function, lower, upper, increasing):
    def step(_, bracket):
        lo, hi = bracket
        mid = (lo + hi) / 2.
        go_right = (function(mid) < 0.) == increasing
        return jnp.where(go_right, mid, lo), jnp.where(go_right, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 54, step, (lower, upper))
    return (lo + hi) / 2.


def _root(residual, lo, hi, increasing, active):
    def solve():
        return jax.lax.custom_root(
            residual, (lo + hi) / 2.,
            lambda f, _: _bisect(f, lo, hi, increasing),
            lambda linear, y: y / linear(jnp.ones_like(y)),
        )

    return jax.lax.cond(active, solve, lambda: jnp.zeros_like(lo))


def momentum_joins(beam, outgoing, lepton_mass, recoil_mass, energy_at_zero,
                   remnant_denominator, cap, q2_floor, *, q2_contacts=()):
    """Split a fixed outgoing-energy projection under the quadratic binding.

    At each allowed lab Q² the recoil sphere contacts the momentum domain
    when E0 − p²/(2D) + omega = hypot(Mf, p ± |q|). The residual is
    strictly concave when D>0. Its sole possible stationary point separates
    a rising and a falling interval. Bracket these independently and use
    implicit derivatives only at simple interior crossings.
    """
    omega = beam - outgoing
    incident = _positive_root((beam-lepton_mass)*(beam+lepton_mass))
    final = _positive_root((outgoing-lepton_mass)*(outgoing+lepton_mass))
    center = 2*(beam*outgoing-lepton_mass**2)
    width = 2*incident*final
    q2_lower, q2_upper = jnp.maximum(q2_floor,center-width), center+width
    transfers = jnp.concatenate((jnp.stack((q2_lower,q2_upper)),jnp.asarray(q2_contacts)))
    zero = jnp.zeros_like(cap)
    valid = (final>0.) & (remnant_denominator>0.) & (recoil_mass>0.) & (cap>0.)
    denominator = jnp.where(remnant_denominator>0.,remnant_denominator,1.)

    def transfer(q2):
        spatial = _positive_root(omega**2+q2)
        active = valid & (q2>=q2_lower) & (q2<=q2_upper)

        def branch(sign):
            q = sign*spatial

            def residual(p):
                return energy_at_zero+omega-p*p/(2*denominator)-jnp.hypot(recoil_mass,p+q)

            def slope(p):
                return -p/denominator-(p+q)/jnp.hypot(recoil_mass,p+q)

            initial_slope, final_slope = slope(zero), slope(cap)
            stationarity = (initial_slope>0.) & (final_slope<0.)
            # The maximizing point only partitions the two brackets. A
            # contact derivative depends on the residual at its root, not
            # on how the bisection bracket was constructed.
            pivot = jax.lax.cond(active & stationarity,
                lambda: _bisect(slope,zero,cap,False),
                lambda: jnp.where(initial_slope<=0.,zero,cap))
            start, middle, end = residual(zero), residual(pivot), residual(cap)
            first = _root(residual,zero,pivot,True,active & (start<0.) & (middle>0.))
            second = _root(residual,pivot,cap,False,active & (middle>0.) & (end<0.))
            tie = active & ((start==0.) | (end==0.) | (stationarity & (middle==0.)))
            return jnp.stack((first,second)),tie

        return jax.lax.map(branch,jnp.array([-1.,1.]))

    roots,ties = jax.lax.map(transfer,transfers)
    opening = pauli_momentum_join(beam,outgoing,recoil_mass,energy_at_zero,denominator,0.)
    return jnp.concatenate((roots.ravel(),jnp.atleast_1d(opening))),jnp.any(ties)


def pauli_momentum_join(beam, outgoing, recoil_mass, energy_at_zero, denominator, kf):
    """Momentum where the same binding law reaches the recoil-energy gate."""
    available = energy_at_zero+beam-outgoing-jnp.hypot(recoil_mass,kf)
    return _positive_root(2*denominator*available)


def total_pauli_momentum_joins(beam, recoil_mass, energy_at_zero, denominator,
                              cap, kf, q2_floor):
    """Collinear Pauli contacts on the lower and backward massless Q² faces.

    Write H(p) = H0 - p²/(2D) for the bound hit energy and Ef for the
    energy at the final Fermi surface. Each face satisfies
    (H-Ef+shift)² + q = (p ± kF)². Both sides are polynomials in
    the original momentum, so monotone-interval isolation retains every
    simple root inside the histogram. The Eprime=0 opening is separate.
    """
    half = cap / 2.
    ef = jnp.hypot(recoil_mass, kf)
    # p = half * (1+x), x in [-1,1].
    kinetic = -half**2/(2*denominator) * jnp.array([1.,2.,1.])

    def face(args):
        shift, floor = args
        h = kinetic.at[0].add(energy_at_zero-ef+shift)

        def collinear(sign):
            sphere = jnp.array([half+sign*kf, half])
            poly = jnp.convolve(h,h) - jnp.pad(jnp.convolve(sphere,sphere),(0,2))
            poly = poly.at[0].add(floor)

            def residual(p):
                offset = energy_at_zero-p*p/(2*denominator)-ef+shift
                return offset*offset+floor-(p+sign*kf)**2

            return _physical_roots(poly,residual,half,half)

        return jax.lax.map(collinear,jnp.array([-1.,1.]))

    roots,ties = jax.lax.map(face,(jnp.array([0.,2.*beam]),jnp.array([q2_floor,0.])))
    opening = pauli_momentum_join(beam,0.,recoil_mass,energy_at_zero,denominator,kf)
    return jnp.concatenate((roots.ravel(),jnp.atleast_1d(opening))),jnp.any(ties)
