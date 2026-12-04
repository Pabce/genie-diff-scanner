"""Developing bounded numerical profile for the pinned native Bardin Li2.

This is an independent array expression of the embedded 15/31 quadrature and
its error test, with at most one midpoint subdivision. Mathematical nodes and
weights are the standard Gauss–Kronrod31 constants, verified against installed
GSL and recorded with attribution in review-bardin-rule-v2/rule31-primary.json.
No GSL/ROOT runtime, adaptive callback or derivative wrapper is used.

The physical Bardin arguments lie in [-100000,1]. Failure to meet the literal
native error criterion within this bounded topology is explicit, not an
uncontrolled approximation. Qualification against the native observer is pending.
"""
from typing import NamedTuple
import jax.numpy as jnp

_X=(.9980022986933971,.9879925180204854,.9677390756791391,.937273392400706,
    .8972645323440819,.8482065834104272,.790418501442466,.7244177313601701,
    .650996741297417,.5709721726085388,.4850818636402397,.3941513470775634,
    .29918000715316884,.20119409399743451,.1011420669187175,0.)
_K=(.005377479872923349,.015007947329316122,.02546084732671532,.03534636079137585,
    .04458975132476488,.05348152469092809,.06200956780067064,.06985412131872826,
    .07684968075772038,.08308050282313302,.08856444305621176,.09312659817082532,
    .09664272698362368,.09917359872179196,.10076984552387559,.10133000701479154)
_G=(.03075324199611727,.07036604748810812,.10715922046717194,.13957067792615432,
    .16626920581699392,.1861610000155622,.19843148532711158,.2025782419255613)


class EmbeddedRule(NamedTuple):
    value:object
    error:object
    absolute_integral:object
    mean_deviation:object
    raw_difference:object


class NativeResult(NamedTuple):
    value:object
    estimated_error:object
    panels:object
    defined:object
    derivative_branch_defined:object
    decision_margin:object


def embedded_rule(z,lower,upper):
    """Embedded Gauss15/Kronrod31 estimates of the truncated log integrand."""
    half=(upper-lower)/2;center=(upper+lower)/2;x=jnp.asarray(_X);wk=jnp.asarray(_K);wg=jnp.asarray(_G)
    def integrand(t):return jnp.log(1-z*t)/t
    left=integrand(center-half*x[:-1]);right=integrand(center+half*x[:-1]);middle=integrand(center)
    pair=left+right
    kronrod=jnp.dot(wk[:-1],pair)+wk[-1]*middle
    gauss=jnp.dot(wg[:-1],pair[1::2])+wg[-1]*middle
    absolute=jnp.dot(wk[:-1],jnp.abs(left)+jnp.abs(right))+wk[-1]*jnp.abs(middle)
    mean=kronrod/2
    deviation=jnp.dot(wk[:-1],jnp.abs(left-mean)+jnp.abs(right-mean))+wk[-1]*jnp.abs(middle-mean)
    value=kronrod*half;absolute*=jnp.abs(half);deviation*=jnp.abs(half)
    difference=jnp.abs((kronrod-gauss)*half)
    rescale=(deviation>0)&(difference>0)
    ratio=jnp.where(rescale,200*difference/jnp.where(deviation>0,deviation,1.),1.)
    error=jnp.where(rescale,deviation*jnp.minimum(1.,ratio**1.5),difference)
    eps=jnp.finfo(jnp.float64).eps;tiny=jnp.finfo(jnp.float64).tiny
    error=jnp.where(absolute>tiny/(50*eps),jnp.maximum(error,50*eps*absolute),error)
    return EmbeddedRule(value,error,absolute,deviation,difference)


def decision_uncertainty(rule):
    """Conservative empirical guard for the conditioned embedded error test.

    In the unsaturated branch, error = 200**1.5 * D**1.5 / sqrt(resasc),
    with D = abs(K-G); hence d(error)/dD = 1.5*error/D. The subtraction
    amplifies roundoff near the acceptance boundary. This guard covers the
    observed native/JAX discrepancy; it is not a rigorous libm error bound.
    """
    eps=jnp.finfo(jnp.float64).eps
    difference=jnp.where(rule.raw_difference>0,rule.raw_difference,1.)
    sensitivity=jnp.maximum(1.,1.5*rule.error/difference)
    return 256*eps*((2*rule.absolute_integral+1)*sensitivity+rule.error)


def native_li2(z):
    """Literal bounded QAG decision: one31 panel, or two31 half-panels.

    Returned error is the native quadrature estimator, not a physical uncertainty
    or rigorous accuracy bound. Numeric mesh-decision ties have no certified
    two-sided derivative even though each fixed branch is differentiable.
    """
    z=jnp.asarray(z)
    if z.ndim!=0:raise ValueError('Scalar Li2 argument required; use vmap for batches')
    valid=jnp.isfinite(z)&(z>=-1e5)&(z<=1);safe=jnp.where(valid,z,0.)
    whole=embedded_rule(safe,.01,.99);left=embedded_rule(safe,.01,.5);right=embedded_rule(safe,.5,.99)
    tolerance=jnp.maximum(1.,1e-4*jnp.abs(whole.value))
    first_ok=((whole.error<=tolerance)&(whole.error!=whole.mean_deviation))|(whole.error==0)
    halves=left.value+right.value
    half_error=whole.error+(left.error+right.error-whole.error)
    half_tolerance=jnp.maximum(1.,1e-4*jnp.abs(whole.value+(halves-whole.value)))
    defined=valid&(first_ok|(half_error<=half_tolerance))
    value=jnp.where(first_ok,whole.value,halves);error=jnp.where(first_ok,whole.error,half_error)
    margin=jnp.abs(whole.error-tolerance)
    eps=jnp.finfo(jnp.float64).eps
    first_guard=decision_uncertainty(whole)+256*eps*tolerance
    away=margin>first_guard
    second_margin=jnp.abs(half_error-half_tolerance)
    second_guard=decision_uncertainty(left)+decision_uncertainty(right)
    second_guard+=256*eps*(jnp.abs(whole.error)+left.error+right.error+half_tolerance)
    away &= first_ok|(second_margin>second_guard)
    margin=jnp.minimum(margin,jnp.where(first_ok,jnp.inf,second_margin))
    # If the error estimator saturates its mean-deviation bound, QAG forces a
    # split. Such estimator branch ties are retained as unqualified derivatives.
    away &= (whole.error!=whole.mean_deviation)|(whole.error==0)
    # Domain endpoints have no two-sided in-profile derivative. Tiny arguments
    # exhibit roundoff-driven mean-deviation ties on either sign. Their values
    # are retained, but the broad derivative certificate excludes that region.
    away &= (z>-1e5)&(z<1)&(jnp.abs(z)>=1e-6)
    return NativeResult(jnp.where(defined,value,jnp.nan),jnp.where(defined,error,jnp.nan),
                        jnp.where(first_ok,1,2),defined,defined&away,margin)


def native_mesh_value_envelope(z):
    """Maximum one/two-panel value change at a conditioned decision tie."""
    result = native_li2(z)
    whole = embedded_rule(z,.01,.99).value
    halves = embedded_rule(z,.01,.5).value + embedded_rule(z,.5,.99).value
    gap = jnp.where(result.derivative_branch_defined,0.,jnp.abs(whole-halves))
    return jnp.where(result.defined,gap,jnp.inf)


def native_li2_ordered(z):
    """Native-order first-panel arithmetic for scalar CPU x64 point evaluation.

    Use a scalar map when batching. A vectorized map can lower the logarithm
    and accumulation differently at adjacent installed mesh decisions.
    """
    import jax

    barrier = jax.lax.optimization_barrier
    valid = jnp.isfinite(z) & (z >= -1e5) & (z <= 1)
    safe = jnp.where(valid, z, 0.)
    k, g = jnp.asarray(_K), jnp.asarray(_G)
    offsets = barrier(.49*jnp.asarray(_X[:-1]))

    def integrand(t):
        return jnp.log(1-barrier(safe*t))/t

    middle = integrand(.5)
    left, right = integrand(.5-offsets), integrand(.5+offsets)
    pairs = left+right
    absolute_pairs = jnp.abs(left)+jnp.abs(right)

    def embedded_node(j, sums):
        kronrod, gauss, absolute = sums
        i = 2*j+1
        return (k[i]*pairs[i]+kronrod, g[j]*pairs[i]+gauss,
                k[i]*absolute_pairs[i]+absolute)

    def added_node(j, sums):
        kronrod, absolute = sums
        i = 2*j
        return k[i]*pairs[i]+kronrod, k[i]*absolute_pairs[i]+absolute

    start = middle*k[-1]
    kronrod, gauss, absolute = jax.lax.fori_loop(
        0, 7, embedded_node, (start, middle*g[-1], jnp.abs(start)))
    kronrod, absolute = jax.lax.fori_loop(0, 8, added_node, (kronrod, absolute))
    mean = kronrod/2
    distances = jnp.abs(left-mean)+jnp.abs(right-mean)
    deviation = .49*jax.lax.fori_loop(
        0, 15, lambda i,s: k[i]*distances[i]+s, k[-1]*jnp.abs(middle-mean))
    difference = jnp.abs((kronrod-gauss)*.49)
    ratio = 200*difference/jnp.where(deviation > 0, deviation, 1.)
    error = jnp.where((deviation > 0) & (difference > 0),
                      deviation*jnp.minimum(1., ratio**1.5), difference)
    error = jnp.maximum(error, 50*jnp.finfo(jnp.float64).eps*.49*absolute)
    first = ((error <= 1.) & (error != deviation)) | (error == 0)

    def split():
        return embedded_rule(safe,.01,.5).value + embedded_rule(safe,.5,.99).value

    value = jax.lax.cond(first,lambda: kronrod*.49,split)
    return jnp.where(valid,value,jnp.nan), jnp.where(first,1,2)
