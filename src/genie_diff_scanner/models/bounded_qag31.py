"""Bounded literal GSL QAG31 rule and first midpoint split.

Mathematical constants and estimator attribution are inherited from the
separately audited Bardin rule. This generic helper never promotes a request
that would need further native subdivisions. A numerical estimator is not a
rigorous error bound or a physics uncertainty.
"""
import jax
import jax.numpy as jnp
from .bardin_quadrature import _X,_K,_G,EmbeddedRule,NativeResult,decision_uncertainty


def embedded(function,lower,upper):
    half=(upper-lower)/2;center=(upper+lower)/2
    x=jnp.asarray(_X);wk=jnp.asarray(_K);wg=jnp.asarray(_G)
    left=jax.vmap(function)(center-half*x[:-1])
    right=jax.vmap(function)(center+half*x[:-1]);middle=function(center)
    pair=left+right;kronrod=jnp.dot(wk[:-1],pair)+wk[-1]*middle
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


def two_panel(function,lower,upper,*,absolute_tolerance,relative_tolerance):
    """One native panel or its midpoint children, with explicit acceptance."""
    lower,upper,atol,rtol=map(jnp.asarray,(lower,upper,absolute_tolerance,relative_tolerance))
    if any(x.ndim!=0 for x in (lower,upper,atol,rtol)):
        raise ValueError('Scalar limits/tolerances required')
    eps=jnp.finfo(jnp.float64).eps
    valid=jnp.all(jnp.isfinite(jnp.stack((lower,upper,atol,rtol))))&(atol>=0)&(rtol>=0)
    valid &= (atol>0)|((rtol>=50*eps)&(rtol>=5e-29))
    whole=embedded(function,lower,upper);mid=(lower+upper)/2
    left=embedded(function,lower,mid);right=embedded(function,mid,upper)
    tolerance=jnp.maximum(atol,rtol*jnp.abs(whole.value))
    first=((whole.error<=tolerance)&(whole.error!=whole.mean_deviation))|(whole.error==0)
    halves=left.value+right.value
    refined=whole.value+(halves-whole.value)
    error=whole.error+(left.error+right.error-whole.error)
    second_tolerance=jnp.maximum(atol,rtol*jnp.abs(refined))
    initial_roundoff=(whole.error<=50*eps*whole.absolute_integral)&(whole.error>tolerance)
    defined=valid&~initial_roundoff&(first|(error<=second_tolerance))
    value=jnp.where(first,whole.value,halves);estimate=jnp.where(first,whole.error,error)
    defined &= jnp.isfinite(value)&jnp.isfinite(estimate)&(estimate>=0)
    eps=jnp.finfo(jnp.float64).eps
    margin=jnp.abs(whole.error-tolerance)
    away=margin>decision_uncertainty(whole)+256*eps*tolerance
    second_margin=jnp.abs(error-second_tolerance)
    away &= first|(second_margin>decision_uncertainty(left)+decision_uncertainty(right)+256*eps*(jnp.abs(whole.error)+left.error+right.error+second_tolerance))
    away &= (whole.error!=whole.mean_deviation)|(whole.error==0)
    return NativeResult(jnp.where(defined,value,jnp.nan),jnp.where(defined,estimate,jnp.nan),
        jnp.where(first,1,2),defined,defined&away,jnp.minimum(margin,jnp.where(first,jnp.inf,second_margin)))
