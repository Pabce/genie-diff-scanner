"""Weak empirical-MEC shape integrated over the native reweighting rectangle.

This is a deterministic projection of the MECXSec/Fast integration domain,
not the normal selected-QE total and not GENIE's stochastic MISER algorithm.
All shape controls, NSV-Q3Max, panel boundaries and weights remain live in AD.
The present profile requires a stationary on-shell hit cluster and CC or NC.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Current, Status
from . import mec_empirical as shape

PARAMETER_KEYS = shape.SHAPE_KEYS | {'NSV-Q3Max'}


class Nodes(NamedTuple):
    w: object
    q2: object
    weights: object
    valid: object
    supported: object
    boundary: object
    unqualified_gradient: object


def _panel_cuts(cuts, lower, upper):
    # At equality a redundant cut follows the actual bound. A half-tangent
    # from clip loses boundary motion after the zero-width panel is discarded.
    return jnp.where(cuts <= lower, lower, jnp.where(cuts >= upper, upper, cuts))


def _ordered_edges(cuts):
    """Give duplicate numerical panels a common edge and common tangent."""
    edges = jnp.sort(cuts, stable=True)
    def follow(previous, cut):
        edge = jnp.where(cut == previous, previous, cut)
        return edge, edge
    _, tail = jax.lax.scan(follow, edges[0], edges[1:])
    return jnp.concatenate((edges[:1], tail))


def rectangle(energy, final_mass, q3max):
    """Native MECXSec bounds in lepton total energy and cosine.

    NSV-Q3Max constructs a rectangle, not a sharp momentum-transfer cut.
    At E == NSV-Q3Max native takes the upper-energy branch (cosine >= 0).
    """
    e, ml, qmax = map(jnp.asarray, (energy, final_mass, q3max))
    truncated = e >= qmax
    safe_e = jnp.where(e > 0, e, 1.)
    low = jnp.where(truncated, jnp.sqrt(ml*ml+(e-qmax)**2), ml)
    cmin = jnp.where(truncated, shape._sqrt(1-(qmax/safe_e)**2), -1.)
    return low, e, cmin, jnp.asarray(1.)


def _w_from_lepton(e, mass, ml, lepton, cosine):
    momentum = shape._sqrt(lepton*lepton-ml*ml)
    q = -ml*ml + 2*e*lepton - 2*e*momentum*cosine
    return shape._sqrt(mass*mass-q+2*mass*(e-lepton))


def _cut_crossings(e, mass, ml, qcut, cosine):
    """All squared-equation roots where fixed Q² meets an angle edge.

    Extraneous roots are harmless extra panels. A safe linear limit handles
    cosine = +/-1; no inactive singular square root enters reverse AD.
    """
    d = qcut+ml*ml
    a = e*e*(1-cosine*cosine)
    disc = e*e*cosine*cosine*(d*d-4*a*ml*ml)
    denom = jnp.where(a > 0, 2*a, 1.)
    roots = (e*d+jnp.array([-1., 1.])*shape._sqrt(disc))/denom
    linear = (d*d/4+e*e*cosine*cosine*ml*ml)/jnp.where(e*d > 0, e*d, 1.)
    roots = jnp.where(a > 0, roots, linear)
    w = shape._sqrt(mass*mass-qcut+2*mass*(e-roots))
    return jnp.where((a == 0) | (disc >= 0), w, 0.)


def quadrature_nodes(parameters, energy, w_rule, q2_rule, *, cluster_mass,
                     recoil_mass, final_mass, current):
    """Fixed-capacity W,Q² nodes for the exact stationary weak rectangle.

    W,Q² is related to Tl,cosθ by the native Jacobian. Integration in W,Q²
    therefore uses the unnormalized W,Q² shape directly. Angular roots,
    rectangle corners, tangent points, Q²-cut crossings and Gaussian panels
    are all recomputed from live parameters. Status describes the input/domain;
    callers must assess quadrature refinement before accepting a prediction.
    """
    current = Current(current)
    if current not in (Current.CC, Current.NC):
        raise NotImplementedError('Empirical reweighting EM domain is not yet qualified')
    if set(parameters) != PARAMETER_KEYS:
        raise ValueError('Exactly three shape controls and NSV-Q3Max are required')
    e, mass, recoil, ml = map(jnp.asarray, (energy, cluster_mass, recoil_mass, final_mass))
    qmax = jnp.asarray(parameters['NSV-Q3Max'])
    pp = {k: parameters[k] for k in shape.SHAPE_KEYS}
    valid = jnp.all(jnp.isfinite(jnp.array([e, mass, recoil, ml, qmax, *pp.values()])))
    valid &= (e >= 0)&(mass > 0)&(recoil > 0)&(ml >= 0)&(qmax > 0)
    valid &= (pp['EmpiricalMEC-Mq2d'] > 0)&(pp['EmpiricalMEC-Width'] > 0)
    # Neutralize malformed inputs before any construction, including vmap/AD.
    e, mass, recoil, ml, qmax = [jnp.where(valid, x, fallback) for x, fallback in
                               [(e, 1.), (mass, 1.88), (recoil, 1.88), (ml, .1), (qmax, 1.2)]]
    low_el, high_el, cmin, _ = rectangle(e, ml, qmax)
    threshold = jnp.maximum(0., ((recoil+ml)**2-mass*mass)/(2*mass))
    valid &= (e <= threshold) | (high_el >= low_el)
    wlo, whi, _, _ = shape.shape_limits(e, 1., cluster_mass=mass, final_mass=ml, current=current)
    supported = valid&(e > threshold)&(high_el > low_el)&(wlo >= 0)&(whi > wlo)
    lower = jnp.where(supported, wlo, 1.)
    upper = jnp.where(supported, whi, 1.)
    peak = jnp.where(valid, pp['EmpiricalMEC-Mass'], 2.15)
    width = jnp.where(valid, pp['EmpiricalMEC-Width'], .05)
    cosines = jnp.array([-1., cmin, 1.])
    corners = jax.vmap(lambda c: jax.vmap(lambda el: _w_from_lepton(e, mass, ml, el, c))(
        jnp.array([low_el, high_el])))(cosines).ravel()
    ratio = e*cosines/(mass+e)
    stationary = ml/jnp.sqrt(1-ratio*ratio)
    tangents = jax.vmap(lambda el, c: _w_from_lepton(e, mass, ml, el, c))(
        jnp.clip(stationary, low_el, high_el), cosines)
    qcut = jnp.asarray(1e-4)  # Native kMinQ2Limit, no optional weak XML read.
    cut_angles = jax.vmap(lambda c: _cut_crossings(e, mass, ml, qcut, c))(cosines).ravel()
    cut_energies = shape._sqrt(mass*mass-qcut+2*mass*(e-jnp.array([low_el, high_el])))
    edges = _ordered_edges(jnp.concatenate((jnp.array([lower, upper]), _panel_cuts(jnp.concatenate((
        peak+width*jnp.array([-39., -8., -4., 0., 4., 8., 39.]), corners, tangents,
        cut_angles, cut_energies)), lower, upper))))
    dw = jnp.diff(edges)
    # Quadratic contact at both W endpoints resolves angular-root tangencies.
    u = w_rule.nodes
    mapped = u*u*(3-2*u)
    mapped_weights = w_rule.weights*6*u*(1-u)
    wn = edges[:-1, None]+dw[:, None]*mapped
    wn = jnp.where(dw[:, None] > 0, wn, (lower+upper)/2)

    def at_w(w):
        _, _, ql, qh = shape.shape_limits(e, w, cluster_mass=mass, final_mass=ml, current=current)
        lo = jnp.maximum(ql, mass*mass-w*w)  # outgoing energy <= incoming energy
        hi = jnp.minimum(qh, mass*mass-w*w+2*mass*(e-low_el))
        active = supported&(ql >= 0)&(hi > lo)
        lo, hi = jnp.where(active, lo, .1), jnp.where(active, hi, .1)
        # Squared angular equation N(Q²)^2 = cmin² D(Q²)^2.
        a = e+(mass*mass-w*w)/(2*mass); b = 1/(2*mass)
        aa = 2*e*a-ml*ml; bb = 1+e/mass
        ca = bb*bb-4*e*e*cmin*cmin*b*b
        cb = -2*aa*bb+8*e*e*cmin*cmin*a*b
        cc = aa*aa-4*e*e*cmin*cmin*(a*a-ml*ml)
        disc = cb*cb-4*ca*cc
        roots = (-cb+jnp.array([-1., 1.])*shape._sqrt(disc))/(2*ca)
        roots = jnp.where((cmin >= 0)&(disc >= 0), roots, lo)
        qshape = jnp.where(valid, pp['EmpiricalMEC-Mq2d'], .4)*jnp.array([.1, 1., 4., 16.])
        # A nearly coincident numerical shape cut and physical angular root
        # can leave a few-ulp panel whose midpoint rounds onto the root. Its
        # inside/outside classification then loses a boundary tangent. Keep
        # the value geometry unchanged; this numerical AD exclusion is not a
        # claim that the underlying physical integral is nondifferentiable.
        separation = jnp.abs(qshape[:, None]-roots[None, :])
        # The quadratic subtraction can amplify ulps of its coefficients.
        # Include that root-conditioning scale rather than only |root| ulps.
        root_disc = shape._sqrt(disc)
        root_roundoff = (jnp.abs(cb)+root_disc+(cb*cb+jnp.abs(4*ca*cc))
                         /jnp.where(root_disc > 0,root_disc,1.))/(2*jnp.abs(ca))
        tolerance = 16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,root_roundoff)
        near_root = jnp.any((separation <= tolerance)&(qshape[:, None] > lo)&(qshape[:, None] < hi)
                           &(roots[None, :] > lo)&(roots[None, :] < hi))
        near_root &= active&(cmin >= 0)&(disc >= 0)
        qs = _ordered_edges(jnp.concatenate((jnp.array([lo, hi]), _panel_cuts(roots, lo, hi),
                                      _panel_cuts(qshape, lo, hi))))
        dq = jnp.diff(qs); middle = (qs[1:]+qs[:-1])/2
        lepton = a-b*middle; momentum = shape._sqrt(lepton*lepton-ml*ml)
        numerator = aa-bb*middle
        inside = (cmin < 0) | (numerator >= cmin*2*e*momentum)
        weights = jnp.where(active&inside, dq, 0.)[:, None]*q2_rule.weights
        qn = qs[:-1, None]+dq[:, None]*q2_rule.nodes
        return qn, weights, near_root

    qn, qw, near_root = jax.vmap(at_w)(wn.ravel())
    ww = (dw[:, None]*mapped_weights).ravel()
    weights = ww[:, None, None]*qw
    wvalues = jnp.broadcast_to(wn.ravel()[:, None, None], qn.shape)
    eps = 16*jnp.finfo(jnp.float64).eps
    boundary = (jnp.abs(e-qmax) <= eps*jnp.maximum(1., jnp.maximum(e, qmax)))
    boundary |= (jnp.abs(e-threshold) <= eps*jnp.maximum(1., jnp.maximum(e, threshold)))
    unqualified_gradient = jnp.any((ww != 0)&near_root)
    return Nodes(wvalues.ravel(), qn.ravel(), weights.ravel(), valid, supported, boundary, unqualified_gradient)


def integral(parameters, energy, w_rule, q2_rule, *, cluster_mass, recoil_mass,
             final_mass, current):
    """Raw fixed-rule weak reweighting projection; no estimated error bound."""
    nodes = quadrature_nodes(parameters, energy, w_rule, q2_rule, cluster_mass=cluster_mass,
                             recoil_mass=recoil_mass, final_mass=final_mass, current=current)
    pp = {k: parameters[k] for k in shape.SHAPE_KEYS}
    values = jax.vmap(lambda w, q: shape.shape_wq2(pp, energy, w, q, cluster_mass=cluster_mass,
        final_mass=final_mass, current=current).value)(nodes.w, nodes.q2)
    value = jnp.sum(jnp.where(nodes.weights != 0, nodes.weights*values, 0.))
    result = shape._result(value, nodes.valid, nodes.supported, nodes.boundary)
    gradient = jnp.where(nodes.unqualified_gradient&(result.gradient_status <= Status.PHYSICAL_ZERO),
                         Status.UNQUALIFIED, result.gradient_status)
    return result._replace(gradient_status=gradient)
