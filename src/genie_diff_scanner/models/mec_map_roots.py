"""Live real polynomial boundaries for optional MEC map integration.

Derivative-root isolation and bisection locate roots; implicit differentiation
moves each simple root. This is numerical boundary solving, not a surrogate or a frozen root cache.
The degree is bounded by six (a squared cubic lower boundary). Multiple roots
and roots meeting panel endpoints are explicitly outside the smooth domain.
"""
from typing import NamedTuple
import math
import jax
import jax.numpy as jnp


class RootSet(NamedTuple):
    roots: object
    regular: object


def _evaluate(coefficients,x):
    return jnp.polyval(coefficients[::-1],x)


def affine_coefficients(coefficients,offset,width):
    """Ascending coefficients after x=offset+width*u, with live arguments."""
    c=jnp.asarray(coefficients);n=c.size
    return jnp.stack([sum(c[k]*math.comb(k,j)*offset**(k-j)*width**j for k in range(j,n)) for j in range(n)])


def _isolate(coefficients):
    """All resolved real roots in (0,1), including detected stationary roots.

    Recursive derivative roots partition monotone intervals. Fixed bisection
    avoids ill-conditioned companion matrices for nearly lower-degree cubics.
    A near-double root is retained but its smooth flag is rejected downstream.
    """
    n=coefficients.size-1;scale=jnp.max(jnp.abs(coefficients))
    c=coefficients/jnp.where(scale>0,scale,1.)
    if n==1:
        root=-c[0]/jnp.where(c[1]!=0,c[1],1.)
        active=(c[1]!=0)&(root>0)&(root<1)
        return jnp.array([jnp.where(active,root,0.)]),jnp.array([active])
    critical,crit_active=_isolate(jnp.arange(1,n+1)*c[1:])
    edges=jnp.sort(jnp.concatenate((jnp.array([0.,1.]),jnp.where(crit_active,critical,0.))))
    values=_evaluate(c,edges);tolerance=32*jnp.finfo(jnp.float64).eps*jnp.sum(jnp.abs(c))
    active=(jnp.diff(edges)>0)&(values[:-1]*values[1:]<0)&(jnp.abs(values[:-1])>tolerance)&(jnp.abs(values[1:])>tolerance)
    left,right=edges[:-1],edges[1:];fl=values[:-1]
    def refine(_,state):
        lo,hi,flo=state;mid=(lo+hi)/2;fm=_evaluate(c,mid)
        keep_left=jnp.signbit(flo)!=jnp.signbit(fm);exact=fm==0
        return (jnp.where(exact|~keep_left,mid,lo),jnp.where(exact|keep_left,mid,hi),jnp.where(exact|~keep_left,fm,flo))
    left,right,_=jax.lax.fori_loop(0,64,refine,(left,right,fl))
    stationary=crit_active&(jnp.abs(_evaluate(c,critical))<=tolerance)
    candidates=jnp.concatenate((jnp.where(active,(left+right)/2,jnp.inf),jnp.where(stationary,critical,jnp.inf)))
    roots=jnp.sort(candidates)[:n];valid=jnp.isfinite(roots)
    return jnp.where(valid,roots,0.),valid


def _candidates(coefficients,lower,upper):
    c=affine_coefficients(coefficients,lower,upper-lower)
    roots,active=_isolate(c)
    positions=lower+(upper-lower)*jnp.where(active,roots,0.)
    scale=jnp.max(jnp.abs(c));slope=_evaluate(jnp.arange(1,c.size)*c[1:],roots)
    ambiguous=jnp.any(active&(jnp.abs(slope)<1e-7*jnp.where(scale>0,scale,1.)))
    return positions,active,c,ambiguous


@jax.custom_jvp
def _positions(coefficients,lower,upper):
    return _candidates(coefficients,lower,upper)[0]


@_positions.defjvp
def _positions_jvp(primals,tangents):
    coefficients,lower,upper=primals;dc,dl,du=tangents
    positions,active,_,_=_candidates(coefficients,lower,upper)
    derivative=_evaluate(jnp.arange(1,coefficients.size)*coefficients[1:],positions)
    safe=jnp.where(active&(derivative!=0),derivative,1.)
    tangent=jnp.where(active,-_evaluate(dc,positions)/safe,dl)
    return positions,tangent


def real_roots(coefficients,lower,upper):
    """Return fixed-size roots (inactive entries equal lower) and smooth flag.

    This helper does not certify an entire parameter neighborhood. Callers must
    check quadrature refinement and compare perturbations within one topology.
    """
    c=jnp.asarray(coefficients,dtype=jnp.float64);a,b=map(jnp.asarray,(lower,upper))
    if c.ndim!=1 or not 2<=c.size<=7:raise ValueError('Polynomial degree must be between one and six')
    positions=_positions(c,a,b);_,active,normalized,ambiguous=_candidates(c,a,b)
    scale=jnp.max(jnp.abs(normalized));u=(positions-a)/jnp.where(b>a,b-a,1.)
    slope=_evaluate(jnp.arange(1,c.size)*normalized[1:],u)
    residual=jnp.abs(_evaluate(normalized,u))
    regular=jnp.all(jnp.isfinite(c))&jnp.isfinite(a)&jnp.isfinite(b)&(b>a)&(scale>0)
    regular &= ~ambiguous
    regular &= jnp.all(~active|((residual<1e-8*scale)&(jnp.abs(slope)>1e-9*scale)))
    regular &= (jnp.abs(normalized[0])>1e-12*scale)&(jnp.abs(jnp.sum(normalized))>1e-12*scale)
    return RootSet(positions,regular)
