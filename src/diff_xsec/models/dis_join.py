"""Parameterized reproduction of GENIE's optional 300-knot DIS join spline.

This compatibility mode recomputes knot positions, values and cubic coefficients
inside AD. It preserves a numerical approximation in the native default, not a
new physics smoothing prescription. Direct AGKY evaluation remains available.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from diff_xsec.models.dis_em import multiplicity_suppression


class Spline(NamedTuple):
    x: object
    y: object
    second: object


def build(p,c,neutron):
    lo=c.neutron_mass+c.charged_pion_mass+.001
    x=jnp.linspace(lo,c.wcut+.1,300);h=x[1]-x[0]
    y=jax.vmap(lambda w:jnp.where(w<c.wcut,multiplicity_suppression(p,c,w,neutron),1.))(x)
    # Not-a-knot cubic. Eliminating endpoint second derivatives gives 6*M1
    # and 6*M[n-2] in the two endpoint rows of the interior tridiagonal system.
    n=298;diag=jnp.full(n,4.).at[0].set(6.).at[-1].set(6.)
    lower=jnp.ones(n).at[0].set(0.).at[-1].set(0.)
    upper=jnp.ones(n).at[0].set(0.).at[-1].set(0.)
    rhs=6*(y[2:]-2*y[1:-1]+y[:-2])/(h*h)
    interior=jax.lax.linalg.tridiagonal_solve(lower,diag,upper,rhs[:,None])[:,0]
    second=jnp.concatenate([jnp.array([2*interior[0]-interior[1]]),interior,jnp.array([2*interior[-1]-interior[-2]])])
    return Spline(x,y,second)


def evaluate(s,w):
    i=jnp.clip(jnp.searchsorted(s.x,w,side='right')-1,0,s.x.size-2)
    h=s.x[i+1]-s.x[i];t=(w-s.x[i])/h;a=1-t
    cubic=a*s.y[i]+t*s.y[i+1]+((a**3-a)*s.second[i]+(t**3-t)*s.second[i+1])*h*h/6
    linear=a*s.y[i]+t*s.y[i+1]
    value=jnp.where((s.y[i]==0)|(s.y[i+1]==0),linear,cubic)
    return jnp.where((w>=s.x[0])&(w<=s.x[-1]),jnp.maximum(value,0.),0.)
