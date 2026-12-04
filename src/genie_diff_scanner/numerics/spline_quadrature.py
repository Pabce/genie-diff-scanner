"""Exact cubic-spline sums over a fixed weighted quadrature measure.

Prefix moments replace evaluating every node, without approximating the spline
or detaching its moving knots. A knot crossing changes node allocation, but
matching spline values/first derivatives cancel that artificial boundary term.
The native nonnegative clamp is supported when a live polynomial-minimum check
proves it inactive; otherwise evaluation explicitly returns NaN.
"""
from typing import NamedTuple
import jax.numpy as jnp
import numpy as np

CENTER=1.4
STRIDE=4.
BLOCK=16


class Measure(NamedTuple):
    keys: object
    weights: object
    blocks: object


def prepare(points,*,capacity=None):
    """One (nodes, weights) pair per observable; support must be in (0, 3)."""
    if capacity is None:capacity=sum(len(x)+1 for x,w in points)
    keys=np.empty(capacity);weights=np.empty(capacity);blocks=np.empty(((capacity+BLOCK-1)//BLOCK,4));offset=0
    for i,(x,w) in enumerate(points):
        x=np.asarray(x);w=np.asarray(w)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w)) and np.all(w>=0)):
            raise ValueError('Invalid spline quadrature support/weights')
        keep=w>0;x=x[keep];w=w[keep]
        if not np.all((x>0)&(x<3)):raise ValueError('Spline quadrature support must be in (0, 3)')
        order=np.argsort(x);x=x[order];w=w[order];z=x-CENTER
        key=np.r_[STRIDE*i-1,x+STRIDE*i];weight=np.r_[0.,w]
        # Retain four moments only every BLOCK nodes, before the block's first
        # node. The remaining short sum is evaluated exactly at query time.
        prefix=np.vstack([np.zeros((2,4)),np.cumsum(w[:,None]*z[:,None]**np.arange(4),axis=0)])
        selected=np.arange((-offset)%BLOCK,len(key),BLOCK)
        if offset+len(key)>capacity:raise ValueError('Insufficient quadrature capacity')
        blocks[(offset+selected)//BLOCK]=prefix[selected]
        keys[offset:offset+len(key)]=key;weights[offset:offset+len(key)]=weight;offset+=len(key)
    return Measure(jnp.asarray(keys[:offset]),jnp.asarray(weights[:offset]),jnp.asarray(blocks[:(offset+BLOCK-1)//BLOCK]))


def prefix(measure,idx,point):
    base=(idx//BLOCK)*BLOCK
    raw=base[...,None]+jnp.arange(BLOCK)
    take=jnp.minimum(raw,measure.keys.size-1)
    key=measure.keys[take];start=STRIDE*point-1
    active=(raw<=idx[...,None])&(key>=start[...,None])
    z=jnp.where(active,key-STRIDE*point[...,None]-CENTER,0.)
    weight=jnp.where(active,measure.weights[take],0.)
    partial=jnp.stack([jnp.sum(weight*z**k,axis=-1) for k in range(4)],axis=-1)
    prior=jnp.where((measure.keys[base]>=start)[...,None],measure.blocks[idx//BLOCK],0.)
    return prior+partial



def coefficients(s):
    """Increasing powers of w-CENTER, and a live nonnegativity certificate."""
    h=jnp.diff(s.x);y=s.y[:-1];m=s.second[:-1];d=s.x[:-1]-CENTER
    linear=(y==0)|(s.y[1:]==0)
    a=jnp.where(linear,0.,(s.second[1:]-m)/(6*h))
    b=jnp.where(linear,0.,m/2)
    c=(s.y[1:]-y)/h-jnp.where(linear,0.,h*(2*m+s.second[1:])/6)
    # Check extrema in local coordinates t=w-x_i, avoiding cancellation.
    disc=b*b-3*a*c;root=jnp.sqrt(jnp.maximum(disc,0.))
    den=jnp.where(a!=0,3*a,1.)
    roots=jnp.stack([(-b-root)/den,(-b+root)/den,-c/jnp.where(b!=0,2*b,1.)])
    active=jnp.stack([(a!=0)&(disc>=0),(a!=0)&(disc>=0),(a==0)&(b!=0)])
    active&=(roots>0)&(roots<h)
    vals=((a*roots+b)*roots+c)*roots+y
    nonnegative=jnp.all(s.y>=0)&jnp.all(jnp.where(active,vals,0.)>=0)
    poly=jnp.stack([y-d*c+d*d*b-d**3*a,c-2*d*b+3*d*d*a,b-3*d*a,a],axis=-1)
    return poly,nonnegative


def integrate(measure,s,npoints):
    """Exact sum of native spline(node)*weight, while its clamp is inactive."""
    poly,valid=coefficients(s)
    keys=s.x[None,:]+STRIDE*jnp.arange(npoints)[:,None]
    idx=jnp.searchsorted(measure.keys,keys,side='right')-1
    # Include nodes exactly at the first knot, as native evaluate() does.
    first=jnp.searchsorted(measure.keys,keys[:,0],side='left')-1
    idx=idx.at[:,0].set(first)
    cumulative=prefix(measure,idx,jnp.arange(npoints)[:,None])
    moments=jnp.diff(cumulative,axis=1)
    value=jnp.sum(moments*poly[None,:,:],axis=(1,2))
    return jnp.where(valid&jnp.all((s.x>0)&(s.x<3)),value,jnp.nan)
