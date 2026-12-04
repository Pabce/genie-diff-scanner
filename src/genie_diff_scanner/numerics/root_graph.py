"""Literal default ROOT 6.40 TGraph::Eval linear graph semantics.

Source: ROOT v6-40-00 hist/hist/src/TGraph.cxx, Eval; sorted search follows
TMathBase.h's lower_bound. Input ordering is preserved, including the native
unsorted extrapolation-neighbor scan. No spline or automatic sorting is used.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Graph:
    x: object
    y: object
    sorted_x: bool=False


class Evaluation(NamedTuple):
    value: object
    valid: object
    knot: object


def evaluate(graph,point):
    if not isinstance(graph,Graph) or type(graph.sorted_x)is not bool:raise TypeError('Graph with static native sorted-X bit required')
    x,y=jnp.asarray(graph.x),jnp.asarray(graph.y);q=jnp.asarray(point)
    if x.ndim!=1 or y.shape!=x.shape or q.ndim:raise ValueError('Paired graph vectors and scalar evaluation point required')
    n=x.shape[0];valid=jnp.all(jnp.isfinite(x))&jnp.all(jnp.isfinite(y))&jnp.isfinite(q)
    if graph.sorted_x:valid &= jnp.all(jnp.diff(x)>=0)
    if n==0:return Evaluation(jnp.asarray(0.,dtype=jnp.result_type(q,1.)),valid,jnp.asarray(False))
    if n==1:return Evaluation(jnp.where(valid,y[0],jnp.nan),valid,jnp.asarray(False))
    exact=jnp.any(q==x);first=jnp.argmax(q==x)
    if graph.sorted_x:
        position=jnp.searchsorted(x,q,side='left');low=jnp.maximum(0,position-1);low=jnp.minimum(low,n-2);up=low+1
    else:
        def scan(i,state):
            low,up,low2,up2=state
            below=x[i]<q;above=x[i]>q
            newlow=below&((low<0)|(x[i]>x[jnp.maximum(low,0)]))
            newup=above&((up<0)|(x[i]<x[jnp.maximum(up,0)]))
            # ROOT retains its first secondary candidate unless a new primary
            # replaces it. Sorting here would change unsorted extrapolation.
            low2=jnp.where(newlow,low,jnp.where(below&(low2<0),i,low2))
            up2=jnp.where(newup,up,jnp.where(above&(up2<0),i,up2))
            return jnp.where(newlow,i,low),jnp.where(newup,i,up),low2,up2
        low,up,low2,up2=jax.lax.fori_loop(0,n,scan,(-1,-1,-1,-1))
        oldlow=low;low=jnp.where(up<0,low2,low);up=jnp.where(up<0,oldlow,up)
        oldup=up;up=jnp.where(low<0,up2,up);low=jnp.where(low<0,oldup,low)
        valid &= exact|((low>=0)&(up>=0))
        low=jnp.maximum(low,0);up=jnp.maximum(up,0)
    dx=x[low]-x[up];interpolated=y[up]+(q-x[up])*(y[low]-y[up])/jnp.where(dx!=0,dx,1.)
    value=jnp.where(exact,y[first],jnp.where(dx==0,y[low],interpolated))
    return Evaluation(jnp.where(valid,value,jnp.nan),valid,exact)
