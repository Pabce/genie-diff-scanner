"""Full ordinary support for explicit NN, NP and PP single-kaon contributions.

No native stochastic Integral is reproduced. This is the integral of the owning
dTl dTk dcos(theta_l) dphi density, in GeV^-2 per nucleus. The accepted NN implementation remains separate; this reaction-general extension
retains NP's source-specific event mass and its distinct global threshold.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import strange_kaon as density
from . import strange_kaon_azimuth as azimuth
from .strange_kaon_projection import support as kaon_support
from ..core.contracts import Prediction, Status


class OutgoingSupport(NamedTuple):
    momentum_lower: object
    momentum_backward: object
    momentum_upper: object
    valid: object
    nonempty: object
    supported: object


def support(energy, *, reaction, hit_mass, lepton_mass, constants):
    """Two-body lepton/recoil-cluster edges, retaining the global native veto.

    The event recoil cluster uses m+mk: neutron/K+ for NN, neutron/K0
    for NP, proton/K+ for PP. NP global threshold instead uses proton. Momentum zero
    is included whenever attainable; the backward edge partitions full angular
    support from the forward cap. All boundaries remain numerical JAX inputs.
    """
    if reaction not in ('NN', 'NP', 'PP'):
        raise ValueError('Explicit NN/NP/PP reaction required')
    e, mi, ml = map(jnp.asarray, (energy, hit_mass, lepton_mass))
    if any(x.ndim for x in (e, mi, ml)):
        raise ValueError('Scalar energy and masses required')
    c = constants
    valid = (jnp.all(jnp.isfinite(jnp.asarray(tuple(c)+(e, mi, ml))))
             & jnp.all(jnp.asarray(c)>0) & (e>0) & (mi>0) & (ml>0))
    e, mi, ml = [jnp.where(valid, x, f) for x, f in ((e, 2.), (mi, .94), (ml, .106))]
    m = c.proton_mass if reaction == 'PP' else c.neutron_mass
    mf = c.neutron_mass if reaction == 'NN' else c.proton_mass
    mk = c.kaon_neutral_mass if reaction == 'NP' else c.kaon_charged_mass
    r = m+mk
    s = m*m+2*m*e
    threshold = ((mf+ml+mk)**2-mi*mi)/(2*mi)
    lam = (s-(r+ml)**2)*(s-(r-ml)**2)
    arithmetic = jnp.all(jnp.isfinite(jnp.asarray((s, threshold, lam))))
    opened = valid & arithmetic & (e>threshold) & (s>(r+ml)**2)
    root = jnp.sqrt(jnp.where(opened, lam, 1.))
    ss = jnp.where(opened, s, 1.)
    a = e*(ss+ml*ml-r*r)
    b = (e+m)*root
    lo = jnp.maximum(0., (a-b)/(2*ss))
    back = jnp.maximum(0., (b-a)/(2*ss))
    hi = (a+b)/(2*ss)
    finite = jnp.all(jnp.isfinite(jnp.asarray((lo, back, hi))))
    nonempty = opened & finite & (hi>lo)
    return OutgoingSupport(*[jnp.where(nonempty, x, 0.) for x in (lo, back, hi)],
                           valid, nonempty, arithmetic & finite)


def angular_lower(energy, momentum, lepton_mass, constants, *, reaction):
    """Unclipped W=m+mk angular boundary; caller selects the exact partition."""
    m = constants.proton_mass if reaction == 'PP' else constants.neutron_mass
    mk = constants.kaon_neutral_mass if reaction == 'NP' else constants.kaon_charged_mass
    el = jnp.sqrt(momentum*momentum+lepton_mass*lepton_mass)
    return ((m+mk)**2-m*m-lepton_mass*lepton_mass-2*m*energy
            +2*(energy+m)*el)/(2*energy*momentum)


def rule(energy, *, reaction, hit_mass, lepton_mass, constants,
         momentum_order=16, angular_order=16, kaon_order=32):
    """Return (Tl,Tk,cosθ) nodes and ordinary measure weights, excluding dphi.

    p_l removes the square root at Tl=0, with dTl=p_l/El dp_l. Above the
    backward edge, cosθ=cmin+(1-cmin)u² resolves the recoil-cluster threshold.
    The exact existing live kaon support supplies dTk. No angular cutoff is used.
    """
    orders = (momentum_order, angular_order, kaon_order)
    if any(type(x) is not int or x<2 for x in orders):
        raise ValueError('Static quadrature orders >=2 required')
    b = support(energy, reaction=reaction, hit_mass=hit_mass,
                lepton_mass=lepton_mass, constants=constants)
    def legendre(n):
        z, w = np.polynomial.legendre.leggauss(n)
        return jnp.asarray((z+1)/2), jnp.asarray(w/2)
    zp, wp = legendre(momentum_order)
    zc, wc = legendre(angular_order)
    zk, wk = legendre(kaon_order)
    # An empty partition gets safe interior evaluation coordinates and zero
    # weights; singular endpoints are never evaluated in a live partition.
    intervals = ((b.momentum_lower, b.momentum_backward, False),
                 (jnp.maximum(b.momentum_lower, b.momentum_backward), b.momentum_upper, True))
    point_parts, weight_parts = [], []
    for lower, upper, capped in intervals:
        active = b.valid & b.nonempty & b.supported & (upper>lower)
        # Both ends meet recoil-threshold corners in the full outgoing domain.
        # A sine-square coordinate resolves their half-integer endpoint powers
        # while preserving every point of the original open momentum interval.
        fraction = jnp.sin(jnp.pi*zp/2)**2
        dp = (upper-lower)*(jnp.pi/2)*jnp.sin(jnp.pi*zp)
        p = jnp.where(active, lower+(upper-lower)*fraction, .4)
        el = jnp.sqrt(p*p+lepton_mass*lepton_mass)
        tl = p*p/(el+lepton_mass)
        pl_weights = jnp.where(active, dp*wp*p/el, 0.)
        if capped:
            cl = angular_lower(energy, p, lepton_mass, constants, reaction=reaction)
            cl = jnp.where(active, cl, .9)
            ct = cl[:, None]+(1-cl[:, None])*zc[None, :]**2
            ct_weights = (1-cl[:, None])*2*zc[None, :]*wc[None, :]
        else:
            ct = jnp.broadcast_to(-1+2*zc[None, :], (momentum_order, angular_order))
            ct_weights = jnp.broadcast_to(2*wc[None, :], ct.shape)
        tls = jnp.broadcast_to(tl[:, None], ct.shape).ravel()
        cts = ct.ravel()
        def inner(t, ct):
            return kaon_support(energy, t, ct, reaction=reaction, hit_mass=hit_mass,
                                lepton_mass=lepton_mass, constants=constants)
        kb = jax.vmap(inner)(tls, cts)
        tk = kb.lower[:, None]+(kb.upper-kb.lower)[:, None]*zk[None, :]
        tw = (kb.upper-kb.lower)[:, None]*wk[None, :]
        wt = (pl_weights[:, None]*ct_weights).ravel()[:, None]*tw
        point_parts.append(jnp.stack((jnp.broadcast_to(tls[:, None], tk.shape), tk,
                                     jnp.broadcast_to(cts[:, None], tk.shape)), axis=-1).reshape(-1, 3))
        weight_parts.append(wt.ravel())
    return jnp.concatenate(point_parts), jnp.concatenate(weight_parts), b


def prediction(parameters, energy, *, reaction, target, probe_pdg, hit_mass,
               lepton_mass, constants, momentum_order=16, angular_order=16,
               kaon_order=32):
    """Full selected reaction contribution, GeV^-2 per nucleus; raw AD unqualified."""
    if probe_pdg not in (12, 14, 16):
        raise NotImplementedError('Native interaction list supports positive neutrinos only')
    if set(parameters) != set(density.KEYS):
        raise ValueError('All six owning XML controls required')
    points, weights, b = rule(energy, reaction=reaction, hit_mass=hit_mass,
        lepton_mass=lepton_mass, constants=constants, momentum_order=momentum_order,
        angular_order=angular_order, kaon_order=kaon_order)
    pvalid = jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values())))) & (parameters['PionDecayConstant']>0)
    def evaluate(point):
        r = azimuth.azimuth(parameters, energy, point[0], point[1], point[2],
            reaction=reaction, target=target, probe_pdg=probe_pdg, hit_mass=hit_mass,
            lepton_mass=lepton_mass, constants=constants)
        return r.values[0], r.value_status[0]
    values, statuses = jax.lax.map(jax.checkpoint(evaluate), points, batch_size=8)
    active = weights!=0
    value = jnp.sum(jnp.where(active, values*weights, 0.))
    status = jnp.max(jnp.where(active, statuses, Status.OK))
    status = jnp.where(jnp.any(active & (statuses==Status.INVALID_INPUT)), Status.INVALID_INPUT, status)
    status = jnp.where(~b.supported, Status.UNSUPPORTED, status)
    status = jnp.where(~b.valid | ~pvalid, Status.INVALID_INPUT, status)
    status = jnp.where((status<=Status.PHYSICAL_ZERO) & ~jnp.isfinite(value), Status.UNQUALIFIED, status)
    status = jnp.where(status<=Status.PHYSICAL_ZERO, jnp.where(value==0, Status.PHYSICAL_ZERO, Status.OK), status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO, value, jnp.nan)[None],
        status[None], jnp.where(status<=Status.PHYSICAL_ZERO, Status.UNQUALIFIED, status)[None], jnp.asarray([jnp.nan]))
