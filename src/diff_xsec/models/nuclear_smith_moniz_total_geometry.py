"""Exact outer switch equations for the regular Smith--Moniz nuclear total.

These are partitions of the existing max/min transfer interval, not changes to
its law. No total or threshold acceptance follows from this helper. The final
simple roots have implicit derivatives of their unsquared physical equations;
curvature and stationary points supply algorithmic brackets only.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import nuclear_smith_moniz_q2 as qgeometry


class Switches(NamedTuple):
    cuts: object
    active: object
    valid: object
    tie: object


def _data(x,q):
    mi,mf,mt,ml,kf,er,mr,e=x
    u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf
    a=(q+mf*mf-b)/2;s=jnp.sqrt(a*a+b*q)
    return u,b,a,s


def _lower(x,q):
    nuclear,fermi,_,_=qgeometry._surfaces(x,q)
    return fermi-nuclear


def _lower_slope(x,q):
    _,mf,mt,_,kf,_,_,_=x;u,b,a,s=_data(x,q)
    return (u-kf*(a+b)/s)/(2*b)-1/(2*mt)


def _upper(x,q):
    _,_,lepton,fermi=qgeometry._surfaces(x,q)
    return fermi-lepton


def _upper_slope(x,q):
    _,mf,_,ml,kf,_,_,e=x;u,b,a,s=_data(x,q)
    return (u+kf*(a+b)/s)/(2*b)-e*ml*ml/(q+ml*ml)**2+1/(4*e)


def _curvature_cuts(x,lo,hi):
    """At most two zeros of upper-gap curvature, from a quadratic.

    Fermi-high''=-kf*mf²/(4*S³), lepton-high''=-2*E*ml²/(q+ml²)³.
    All factors are positive on the declared domain, so cubing introduces no
    extraneous sign branch. These roots are brackets, never integration cuts.
    """
    _,mf,_,ml,kf,_,_,e=x;_,b,_,_=_data(x,lo);d=ml*ml
    kk=(kf*mf*mf/(e*d))**(2/3)
    aa=1-kk;bb=2*(mf*mf+b-kk*d);cc=(mf*mf-b)**2-kk*d*d
    disc=bb*bb-4*aa*cc
    root=jnp.sqrt(jnp.where(disc>0,disc,1.))
    root=jnp.where(disc>=0,jnp.where(disc==0,0.,root),0.)
    t=-.5*(bb+jnp.where(bb>=0,root,-root))
    first=t/jnp.where(aa!=0,aa,1.)
    second=cc/jnp.where(t!=0,t,1.)
    # The exact double root at zero has no interior positive-Q2 effect.
    second=jnp.where(t==0,first,second)
    first=jnp.where(aa!=0,first,-cc/jnp.where(bb!=0,bb,1.))
    roots=jnp.stack((first,second))
    real=jnp.stack((jnp.where(aa!=0,disc>=0,bb!=0),(aa!=0)&(disc>=0)))
    inside=real&jnp.isfinite(roots)&(roots>lo)&(roots<hi)
    return jnp.sort(jnp.where(inside,roots,lo))


def _bracket_root(function,x,lo,hi):
    """Find a root only in a monotone sign bracket, including endpoint roots."""
    fl=function(x,lo);fh=function(x,hi)
    has=(lo<hi)&((fl==0)|(fh==0)|(jnp.signbit(fl)!=jnp.signbit(fh)))
    value=jax.lax.cond(has,lambda _:qgeometry._bisect(function,x,lo,hi),lambda _:lo,None)
    return value,has


@jax.custom_jvp
def _lower_root(x,lo,hi):return qgeometry._bisect(_lower,x,lo,hi)


@_lower_root.defjvp
def _lower_root_jvp(primals,tangents):
    x,lo,hi=primals;tx,_,_=tangents;q=_lower_root(x,lo,hi)
    slope=_lower_slope(x,q)
    return q,-jax.jvp(lambda y:_lower(y,q),(x,),(tx,))[1]/slope


@jax.custom_jvp
def _upper_root(x,lo,hi):return qgeometry._bisect(_upper,x,lo,hi)


@_upper_root.defjvp
def _upper_root_jvp(primals,tangents):
    x,lo,hi=primals;tx,_,_=tangents;q=_upper_root(x,lo,hi)
    slope=_upper_slope(x,q)
    return q,-jax.jvp(lambda y:_upper(y,q),(x,),(tx,))[1]/slope


def _physical_cuts(function,slope,root,x,edges,lo,hi):
    def one(pair):
        a,b=pair;fa=function(x,a);fb=function(x,b)
        has=(a<b)&((fa==0)|(fb==0)|(jnp.signbit(fa)!=jnp.signbit(fb)))
        q=jax.lax.cond(has,lambda _:root(x,a,b),lambda _:lo,None)
        inside=has&(q>lo)&(q<hi)
        return jnp.where(inside,q,lo),inside,inside&(slope(x,q)==0)
    return jax.lax.map(one,jnp.stack((edges[:-1],edges[1:]),axis=1))


def outer_switches(medium,residual_mass,energy,q_lower,q_upper):
    """Up to six live changes of the competing transfer surfaces.

    Scalar regular nuclear inputs require mt>U>0, b>0, positive masses,
    kF>0, binding>=0, and 0<q_lower<q_upper. This helper does not assert that
    the interval is above threshold or that every transfer interval is open.
    Inactive cuts share the lower endpoint. Exact coincident physical roots,
    tangent roots and endpoint switches have no ordinary derivative claim.
    """
    x=jnp.asarray((*medium,residual_mass,energy));lo=jnp.asarray(q_lower);hi=jnp.asarray(q_upper)
    if x.shape!=(8,) or lo.ndim or hi.ndim:raise ValueError('Scalar regular medium and Q2 interval required')
    mi,mf,mt,ml,kf,er,mr,e=x;u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf
    valid=(jnp.all(jnp.isfinite(x))&jnp.isfinite(lo)&jnp.isfinite(hi)&(mi>0)&(mf>0)
           &(mt>u)&(u>0)&(b>0)&(ml>0)&(kf>0)&(er>=0)&(mr>0)&(e>0)&(lo>0)&(hi>lo))
    safe=jnp.asarray((.939565413,.938272081,11.1748631,.1056583745,.221,.025,10.2540193,8.))
    xx=jnp.where(valid,x,safe);a=jnp.where(valid,lo,.001);z=jnp.where(valid,hi,10.)
    # Lower gap is strictly convex: its derivative is strictly increasing.
    stationary,exists=_bracket_root(_lower_slope,xx,a,z)
    lower_edges=jnp.stack((a,jnp.where(exists,stationary,a),z))
    lc,lmask,ltie=_physical_cuts(_lower,_lower_slope,_lower_root,xx,lower_edges,a,z)
    # Upper gap has at most two curvature zeros, hence at most three
    # stationary points and four monotone pieces. No sampled sign scan.
    curvature=_curvature_cuts(xx,a,z);second_edges=jnp.concatenate((jnp.atleast_1d(a),curvature,jnp.atleast_1d(z)))
    def critical(pair):
        q,has=_bracket_root(_upper_slope,xx,*pair)
        return jnp.where(has&(q>a)&(q<z),q,a)
    stationary=jax.lax.map(critical,jnp.stack((second_edges[:-1],second_edges[1:]),axis=1))
    upper_edges=jnp.concatenate((jnp.atleast_1d(a),jnp.sort(stationary),jnp.atleast_1d(z)))
    uc,umask,utie=_physical_cuts(_upper,_upper_slope,_upper_root,xx,upper_edges,a,z)
    cuts=jnp.concatenate((lc,uc));mask=jnp.concatenate((lmask,umask))
    endpoint=(_lower(xx,a)==0)|(_lower(xx,z)==0)|(_upper(xx,a)==0)|(_upper(xx,z)==0)
    duplicate=jnp.any((cuts[:,None]==cuts[None,:])&mask[:,None]&mask[None,:]&jnp.triu(jnp.ones((6,6),dtype=bool),1))
    valid=valid&jnp.all(jnp.isfinite(cuts))
    return Switches(jnp.where(valid,cuts,jnp.nan),mask&valid,valid,valid&(endpoint|jnp.any(ltie)|jnp.any(utie)|duplicate))
