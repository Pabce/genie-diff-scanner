"""Exact current-Q2 slice of the native ROOT triangular GRV98 interpolant.

Preparation stays inside AD. Its Q2 argument must include any live model PDF
floor; the native GRV98 floor/clamp is applied here as in grv98.evaluate. No
parameter-dependent slice may be reused after its input changes.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.assets.grv98 import effective_q2


class Slice(NamedTuple):
    x: object
    log_x: object
    fraction: object
    diagonals: object
    lower_intercept: object
    lower_slope: object
    upper_intercept: object
    upper_slope: object


def prepare(grid,q2):
    """Resolve one live Q2 row into two affine log-x pieces per native cell."""
    gx=jnp.log(grid.x);gq=jnp.log(grid.q2);lq=jnp.log(effective_q2(grid,q2))
    j=jnp.clip(jnp.searchsorted(gq,lq,side='right')-1,0,len(gq)-2)
    v=(lq-gq[j])/(gq[j+1]-gq[j]);a=grid.coefficients
    ll,lr,ul,ur=a[:-1,j],a[1:,j],a[:-1,j+1],a[1:,j+1]
    rising=grid.diagonals[:,j]
    low=(1-v)*ll+v*ul
    low_slope=jnp.where(rising[:,None],ur-ul,lr-ll)
    high=jnp.where(rising[:,None],ll+v*(ur-lr),(1-v)*lr+ul+(v-1)*ur)
    high_slope=jnp.where(rising[:,None],lr-ll,ur-ul)
    return Slice(grid.x,gx,v,rising,low,low_slope,high,high_slope)


def evaluate(sliced,x):
    """Evaluate one x with the original triangle tie and clipping semantics."""
    x=jnp.clip(x,sliced.x[0],sliced.x[-1]);lx=jnp.log(x);gx=sliced.log_x
    i=jnp.clip(jnp.searchsorted(gx,lx,side='right')-1,0,len(gx)-2)
    u=(lx-gx[i])/(gx[i+1]-gx[i]);v=sliced.fraction
    # Keep the original comparisons: rewriting u+v<=1 as u<=1-v can change
    # the selected derivative at an exactly represented triangle crossing.
    upper=jnp.where(sliced.diagonals[i],u>=v,~(u+v<=1))
    lo=sliced.lower_intercept[i]+u*sliced.lower_slope[i]
    hi=sliced.upper_intercept[i]+u*sliced.upper_slope[i]
    t=jnp.where(upper,hi,lo);b=1-x
    t*=jnp.stack([b**3*x**.5,b**4*x**.5,b**7*x**.5,b**7*x**(-.2),b**7*x**(-.2),b**5*x**(-.2)])
    return jnp.stack([t[0],t[1],(t[3]-t[2])/2,(t[3]+t[2])/2,t[4],t[5]])
