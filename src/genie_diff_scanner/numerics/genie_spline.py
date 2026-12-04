"""Live nonuniform native Spline/TSpline3 numerical contract.

Native Spline retains negative cubic values and has an asymmetric fallback
when only the right neighboring knot is zero. These are deliberate parity
choices, distinct from a conventional positive or linear interpolator.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class Spline(NamedTuple):
    x: object
    y: object
    second: object
    valid: object


def prepare(knots, values):
    """Not-a-knot spline via endpoint elimination; all numerical inputs live."""
    x,y=map(jnp.asarray,(knots,values))
    if x.ndim!=1 or y.shape!=x.shape or x.size<5:
        raise ValueError('Matching one-dimensional arrays with at least five knots required')
    dtype=jnp.result_type(x,y,1.);x,y=x.astype(dtype),y.astype(dtype)
    h=jnp.diff(x);slopes=jnp.diff(y)/h
    diagonal=2*(h[:-1]+h[1:]);lower=h[:-1];upper=h[1:]
    rhs=6*jnp.diff(slopes)
    diagonal=diagonal.at[0].set((h[0]+h[1])*(2+h[0]/h[1]))
    upper=upper.at[0].set(h[1]-h[0]**2/h[1])
    diagonal=diagonal.at[-1].set((h[-2]+h[-1])*(2+h[-1]/h[-2]))
    lower=lower.at[-1].set(h[-2]-h[-1]**2/h[-2])
    lower=lower.at[0].set(0.);upper=upper.at[-1].set(0.)
    interior=jax.lax.linalg.tridiagonal_solve(lower,diagonal,upper,rhs[:,None])[:,0]
    first=((h[0]+h[1])*interior[0]-h[0]*interior[1])/h[1]
    last=((h[-2]+h[-1])*interior[-1]-h[-1]*interior[-2])/h[-2]
    second=jnp.concatenate((first[None],interior,last[None]))
    valid=jnp.all(jnp.isfinite(x))&jnp.all(jnp.isfinite(y))&jnp.all(h>0)&jnp.all(jnp.isfinite(second))
    return Spline(x,y,second,valid)


def evaluate(s,coordinate):
    """Literal range, knot-tie, zero-neighbor and signed native value policy."""
    q=jnp.asarray(coordinate);i=jnp.clip(jnp.searchsorted(s.x,q,side='left')-1,0,s.x.size-2)
    h=s.x[i+1]-s.x[i];t=(q-s.x[i])/h;a=1-t
    cubic=a*s.y[i]+t*s.y[i+1]+((a**3-a)*s.second[i]+(t**3-t)*s.second[i+1])*h*h/6
    epsilon=.001*jnp.finfo(jnp.float64).eps
    left=jnp.abs(s.y[i])<epsilon;right=jnp.abs(s.y[i+1])<epsilon
    linear=jnp.where(left,s.y[i+1],s.y[i])*t
    value=jnp.where(left&right,0.,jnp.where(left|right,linear,cubic))
    value=jnp.where(q==s.x[0],jnp.where(jnp.abs(s.y[0])<epsilon,0.,s.y[0]),value)
    value=jnp.where(q==s.x[-1],jnp.where(jnp.abs(s.y[-1])<epsilon,0.,s.y[-1]),value)
    value=jnp.where((q>=s.x[0])&(q<=s.x[-1]),value,0.)
    return jnp.where(s.valid&jnp.isfinite(q),value,jnp.nan)
