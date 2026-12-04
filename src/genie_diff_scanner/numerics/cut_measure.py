"""Piecewise Gaussian integration with a differentiable moving upper limit.

Samples are native integrand evaluations at Gauss nodes, not fitted spectra.
The local interpolating polynomial supplies the quadrature antiderivative and
its boundary derivative. Independent polynomial/p-momentum orders must refine.
Four moments allow exact multiplication by the native cubic DIS join spline.
"""
from typing import NamedTuple
import numpy as np
import jax.numpy as jnp
from genie_diff_scanner.numerics.spline_quadrature import CENTER,coefficients


class Measure(NamedTuple):
    edges: object
    primitive: object
    cumulative: object


def prepare(edges,samples):
    """samples: (cells, Gauss order, channels); edges strictly increasing."""
    edges=np.asarray(edges);samples=np.asarray(samples)
    if not np.all(np.diff(edges)>0) or not np.isfinite(samples).all():
        raise ValueError('Invalid Gaussian measure')
    n=samples.shape[1];x,w=np.polynomial.legendre.leggauss(n)
    leg=np.polynomial.legendre.legvander(x,n-1)
    projection=leg.T*w[None,:]*((2*np.arange(n)+1)/2)[:,None]
    convert=np.stack([np.pad(np.polynomial.legendre.leg2poly(np.eye(n)[i]),(0,n-i-1)) for i in range(n)],axis=1)
    poly=np.einsum('ij,jk,skc->sic',convert,projection,samples)
    half=np.diff(edges)/2;mid=(edges[1:]+edges[:-1])/2-CENTER
    primitive=np.zeros((len(half),4,n+4,samples.shape[2]))
    for k in range(4):
        from math import comb
        weighted=np.zeros((len(half),n+3,samples.shape[2]))
        for j in range(k+1):weighted[:,j:j+n,:]+=poly*(comb(k,j)*mid**(k-j)*half**j)[:,None,None]
        primitive[:,k,1:,:]=weighted*half[:,None,None]/np.arange(1,n+4)[None,:,None]
        primitive[:,k,0,:]=-np.sum(primitive[:,k,1:,:]*(-1.)**np.arange(1,n+4)[None,:,None],axis=1)
    totals=primitive.sum(axis=2)
    cumulative=np.concatenate([np.zeros_like(totals[:1]),np.cumsum(totals,axis=0)])
    return Measure(jnp.asarray(edges),jnp.asarray(primitive),jnp.asarray(cumulative))


def prefix(m,x):
    """Integral through x of density(w)*(w-CENTER)^k, k=0..3."""
    x=jnp.clip(x,m.edges[0],m.edges[-1])
    idx=jnp.clip(jnp.searchsorted(m.edges,x,side='right')-1,0,len(m.edges)-2)
    u=2*(x-m.edges[idx])/(m.edges[idx+1]-m.edges[idx])-1
    coeff=m.primitive[idx]
    # Horner in local coordinates, avoiding global high-power cancellation.
    result=jnp.zeros(coeff.shape[:-2]+(coeff.shape[-1],))
    for i in range(coeff.shape[-2]-1,-1,-1):result=result*u[...,None,None]+coeff[...,i,:]
    return m.cumulative[idx]+result


def joined(m,s,cut,nrb):
    """nrb*spline below cut; unsuppressed above cut. Both limits are live."""
    # Integrate on the union of density panels and native spline intervals.
    # Gauss order integrates their polynomial product exactly. Evaluating both
    # in local coordinates avoids subtracting large global cubic moments near
    # the native join threshold (which corrupted small finite differences).
    _,valid=coefficients(s)
    lo=jnp.maximum(m.edges[0],s.x[0]);hi=jnp.maximum(lo,jnp.minimum(cut,jnp.minimum(m.edges[-1],s.x[-1])))
    edges=jnp.sort(jnp.clip(jnp.concatenate([m.edges,s.x,jnp.array([lo,hi])]),lo,hi))
    mid=(edges[1:]+edges[:-1])/2;half=(edges[1:]-edges[:-1])/2
    order=(m.primitive.shape[-2]+0)//2
    nodes,weights=np.polynomial.legendre.leggauss(order)
    x=mid[:,None]+half[:,None]*jnp.asarray(nodes)
    idx=jnp.clip(jnp.searchsorted(m.edges,mid,side='right')-1,0,len(m.edges)-2)
    scale=(m.edges[idx+1]-m.edges[idx])/2
    u=(x-(m.edges[idx+1]+m.edges[idx])[:,None]/2)/scale[:,None]
    coeff=m.primitive[idx,0,1:,:]*jnp.arange(1,m.primitive.shape[-2])[None,:,None]/scale[:,None,None]
    density=jnp.zeros(x.shape+(coeff.shape[-1],))
    for i in range(coeff.shape[-2]-1,-1,-1):density=density*u[...,None]+coeff[:,None,i,:]
    # The union already resolves spline intervals: search once per interval,
    # not once per Gaussian node. Retain native linear-near-zero behavior.
    si=jnp.clip(jnp.searchsorted(s.x,mid,side='right')-1,0,s.x.size-2)
    h=s.x[si+1]-s.x[si];t=(x-s.x[si,None])/h[:,None];a=1-t
    linear=a*s.y[si,None]+t*s.y[si+1,None]
    cubic=linear+((a**3-a)*s.second[si,None]+(t**3-t)*s.second[si+1,None])*h[:,None]**2/6
    spline=jnp.where(((s.y[si]==0)|(s.y[si+1]==0))[:,None],linear,cubic)
    low=jnp.sum(density*(spline*half[:,None]*jnp.asarray(weights))[:,:,None],axis=(0,1))
    high=m.cumulative[-1,0]-prefix(m,cut)[0]
    return jnp.where(valid,nrb*low+high,jnp.nan)
