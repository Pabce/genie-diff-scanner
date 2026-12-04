"""Pure live optional MEC controls from pinned GENIE b230cbdd.

MECScaleVsW uses a not-a-knot TSpline3 lower boundary and a moving ordered
weight map. Both spline abscissae and ordinates remain differentiable inputs.
Upstream equations/conventions belong to the GENIE Collaboration.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.numerics.cubic import not_a_knot, evaluate


class ControlResult(NamedTuple):
    value: object
    valid: object
    nonsmooth: object


def cubic_spline(x, y, query):
    """Default ROOT TSpline3 polynomial, including end-interval extrapolation."""
    x, y, query = map(jnp.asarray, (x, y, query))
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError('Spline needs matching vectors with at least two knots')
    n = x.size
    if n == 2:
        return y[0] + (query-x[0])*(y[1]-y[0])/(x[1]-x[0])
    if n == 3:
        a = (y[1]-y[0])/(x[1]-x[0])
        b = ((y[2]-y[1])/(x[2]-x[1])-a)/(x[2]-x[0])
        return y[0] + (query-x[0])*(a+(query-x[1])*b)
    return evaluate(not_a_knot(x, y), query)


def qvalue_shift_key(parameters, target_pdg):
    """Static exact-target/default registry lookup; returned value stays live."""
    key = 'QvalueShift@Pdg='+str(target_pdg)
    return key if key in parameters else 'QvalueShiftDefault'


def scale_parameters_valid(parameters):
    """Configuration-domain checks independent of whether a point has support."""
    xs = jnp.asarray(parameters['MECScaleVsW-LowerLimitQ3'])
    ys = jnp.asarray(parameters['MECScaleVsW-LowerLimitQ0'])
    knots = jnp.asarray(parameters.get('MECScaleVsW-WValues', ()))
    weights = jnp.asarray(parameters.get('MECScaleVsW-Weights', ()))
    if xs.ndim != 1 or xs.shape != ys.shape or xs.size < 2:
        raise ValueError('Spline needs matching vectors with at least two knots')
    if knots.ndim != 1 or knots.shape != weights.shape:
        raise ValueError('MEC W knots and weights must have identical vector shape')
    valid = jnp.all(jnp.diff(xs)>0)
    for value in parameters.values():
        valid &= jnp.all(jnp.isfinite(jnp.asarray(value)))
    return valid


def mec_scale(parameters, q0, q3, *, nucleon_mass=(.938272081+.939565413)/2):
    """Native optional MECScaleVsW; unknown error/topology stays explicit.

    The misspelled optional XML names MECScleVsW-* are intentional native keys.
    Absent endpoint weights inherit the live default, not a copied nominal.
    """
    p = parameters
    xs = jnp.asarray(p['MECScaleVsW-LowerLimitQ3'])
    ys = jnp.asarray(p['MECScaleVsW-LowerLimitQ0'])
    knots = jnp.asarray(p.get('MECScaleVsW-WValues', ()))
    weights = jnp.asarray(p.get('MECScaleVsW-Weights', ()))
    if knots.ndim != 1 or knots.shape != weights.shape:
        raise ValueError('MEC W knots and weights must have identical vector shape')
    default = p['MECScaleVsW-Default-Weight']
    lower_weight = p.get('MECScleVsW-LowerLimit-Weight', default)
    upper_weight = p.get('MECScleVsW-UpperLimit-Weight', default)
    lower_q0 = cubic_spline(xs, ys, q3)
    low2 = nucleon_mass**2+2*nucleon_mass*lower_q0-q3*q3+lower_q0**2
    high2 = nucleon_mass**2+2*nucleon_mass*q0
    w2 = nucleon_mass**2+2*nucleon_mass*q0-q3*q3+q0*q0
    # The native negative-event-W² branch is the constant one. Keep inactive
    # square roots away from zero so their singular AD cannot contaminate it.
    safe_root = lambda v: jnp.where(v>0, jnp.sqrt(jnp.where(v>0, v, 1.)), 0.)
    low, high, w = (safe_root(v) for v in (low2, high2, w2))
    # std::map::insert keeps the first value at duplicate abscissae. Configured
    # knots precede upper/lower endpoints, exactly as in the native insertion.
    xx = jnp.concatenate((knots, jnp.array([high, low])))
    yy = jnp.concatenate((weights, jnp.array([upper_weight, lower_weight])))
    index = jnp.arange(xx.size)
    duplicate = jnp.any((xx[:, None] == xx[None, :]) & (index[None, :] < index[:, None]), axis=1)
    order = jnp.argsort(jnp.where(duplicate, jnp.inf, xx), stable=True)
    x = jnp.where(duplicate, jnp.inf, xx)[order]
    y = yy[order]
    count = jnp.sum(~duplicate)
    cell = jnp.clip(jnp.searchsorted(x, w, side='right')-1, 0, jnp.maximum(count-2, 0))
    denominator = x[cell+1]-x[cell]
    interior = y[cell]+(y[cell+1]-y[cell])*(w-x[cell])/jnp.where(denominator>0, denominator, 1.)
    value = jnp.where(w2<0, 1., jnp.where((w<x[0]) | (w>x[jnp.maximum(count-1, 0)]), default, interior))
    finite = jnp.all(jnp.isfinite(xs)) & jnp.all(jnp.isfinite(ys)) & jnp.all(jnp.diff(xs)>0)
    finite &= jnp.all(jnp.isfinite(knots)) & jnp.all(jnp.isfinite(weights))
    finite &= jnp.all(jnp.isfinite(jnp.array([default, lower_weight, upper_weight, q0, q3, nucleon_mass])))
    valid = scale_parameters_valid(parameters) & finite & (nucleon_mass>0) & (q3>=0) & (low2>=0) & (high2>=0) & (count>=2)
    near = lambda a,b: jnp.abs(a-b) <= 16*jnp.finfo(jnp.float64).eps*jnp.maximum(1., jnp.maximum(jnp.abs(a), jnp.abs(b)))
    nonsmooth = jnp.any(duplicate) | jnp.any(near(w, xx)) | near(w2, 0.) | near(low2, 0.) | near(high2, 0.)
    return ControlResult(jnp.where(valid, value, jnp.nan), valid, nonsmooth)
