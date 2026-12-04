"""Live nonuniform not-a-knot cubic interpolation, matching ROOT TSpline3 defaults.

The interpolation rule is a numerical contract; knots and values remain inside
AD. No positivity clamp, smoothing, or zero-neighbor linear fallback is applied.
"""
from typing import NamedTuple
import jax.numpy as jnp


class CubicSpline(NamedTuple):
    knots: object
    coefficients: object  # interval, ascending powers of x - knot
    valid: object


def not_a_knot(knots, values):
    """Construct a spline from at least four strictly ascending finite knots."""
    x, y = jnp.asarray(knots), jnp.asarray(values)
    if x.ndim != 1 or y.shape != x.shape or x.size < 4:
        raise ValueError('Not-a-knot requires matching one-dimensional arrays with >=4 knots')
    dtype=jnp.result_type(x,y,1.)
    x,y=x.astype(dtype),y.astype(dtype)
    h = jnp.diff(x); n=x.size; i=jnp.arange(1,n-1)
    a=jnp.zeros((n,n),dtype=jnp.result_type(x,y))
    a=a.at[i,i-1].set(h[:-1]).at[i,i].set(2*(h[:-1]+h[1:])).at[i,i+1].set(h[1:])
    a=a.at[0,:3].set(jnp.array([-h[1],h[0]+h[1],-h[0]]))
    a=a.at[-1,-3:].set(jnp.array([-h[-1],h[-2]+h[-1],-h[-2]]))
    slope=jnp.diff(y)/h
    rhs=jnp.zeros(n,dtype=a.dtype).at[1:-1].set(6*jnp.diff(slope))
    second=jnp.linalg.solve(a,rhs)
    coef=jnp.stack((y[:-1],slope-h*(2*second[:-1]+second[1:])/6,
                    second[:-1]/2,(second[1:]-second[:-1])/(6*h)),axis=-1)
    valid=jnp.all(jnp.isfinite(x))&jnp.all(jnp.isfinite(y))&jnp.all(h>0)
    return CubicSpline(x,coef,valid)


def evaluate(spline, coordinate):
    """Evaluate with native end-interval extrapolation; domains belong to callers."""
    q=jnp.asarray(coordinate)
    i=jnp.clip(jnp.searchsorted(spline.knots,q,side='right')-1,0,spline.knots.size-2)
    t=q-spline.knots[i];c=spline.coefficients[i]
    value=((c[...,3]*t+c[...,2])*t+c[...,1])*t+c[...,0]
    return jnp.where(spline.valid&jnp.isfinite(q),value,jnp.nan)
