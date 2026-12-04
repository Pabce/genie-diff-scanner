"""Developing regular Smith--Moniz Q2 overlap geometry, not native threshold.

The native public utility brackets roots using DMINFC/Brent. This independent
pure implementation uses strict convexity and monotonicity on a declared
nuclear branch, then implicit root derivatives. Native numerical fallbacks,
light targets, threshold equality and global threshold acceptance are separate.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp


class Q2Bounds(NamedTuple):
    low: object
    high: object
    valid: object
    empty: object
    tie: object
    native_no_overlap: object


def _surfaces(x,q):
    mi,mf,mt,ml,kf,er,mr,e=x
    u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf;a=(q+mf*mf-b)/2
    s=jnp.sqrt(a*a+q*b)
    return ((mr+mf)**2+q-mt*mt)/(2*mt),(a*u-kf*s)/b,e*q/(q+ml*ml)-(q+ml*ml)/(4*e),(a*u+kf*s)/b


def _gap1(x,q):
    _,lo,hi,_=_surfaces(x,q)
    return lo-hi


def _gap2(x,q):
    lo,_,_,hi=_surfaces(x,q)
    return lo-hi


def _slope1(x,q):
    mi,mf,mt,ml,kf,er,mr,e=x
    u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf;a=(q+mf*mf-b)/2;s=jnp.sqrt(a*a+q*b)
    return (u-kf*(a+b)/s)/(2*b)-e*ml*ml/(q+ml*ml)**2+1/(4*e)


def _slope2(x,q):
    mi,mf,mt,ml,kf,er,mr,e=x
    u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf;a=(q+mf*mf-b)/2;s=jnp.sqrt(a*a+q*b)
    return 1/(2*mt)-(u+kf*(a+b)/s)/(2*b)


def _bisect(function,x,lo,hi):
    def step(_,bracket):
        a,b=bracket;m=(a+b)/2;fa=function(x,a);fm=function(x,m)
        same=jnp.signbit(fa)==jnp.signbit(fm)
        return jnp.where(fm==0,m,jnp.where(same,m,a)),jnp.where(fm==0,m,jnp.where(same,b,m))
    # Preserve exact endpoint roots, including a tangent at the minimum.
    # The generic sign bracket otherwise walks away from a zero left endpoint.
    left_zero=function(x,lo)==0;right_zero=function(x,hi)==0
    a=jnp.where(left_zero,lo,jnp.where(right_zero,hi,lo));b=jnp.where(left_zero,lo,hi)
    a,b=jax.lax.fori_loop(0,80,step,(a,b))
    return (a+b)/2


@jax.custom_jvp
def _root1(x,lo,hi):return _bisect(_gap1,x,lo,hi)


@_root1.defjvp
def _root1_jvp(primals,tangents):
    x,lo,hi=primals;tx,_,_=tangents;q=_root1(x,lo,hi);df=_slope1(x,q)
    # A bracket is an algorithmic input, not a physical root dependence. This
    # rule applies to an interior simple root; ties are explicitly unqualified.
    tangent=-jax.jvp(lambda y:_gap1(y,q),(x,),(tx,))[1]/jnp.where(df!=0,df,1.)
    return q,tangent


@jax.custom_jvp
def _root2(x,lo,hi):return _bisect(_gap2,x,lo,hi)


@_root2.defjvp
def _root2_jvp(primals,tangents):
    x,lo,hi=primals;tx,_,_=tangents;q=_root2(x,lo,hi);df=_slope2(x,q)
    return q,-jax.jvp(lambda y:_gap2(y,q),(x,),(tx,))[1]/jnp.where(df!=0,df,1.)


def q2_bounds(medium,residual_mass,energy):
    """Regular nuclear Q2 overlap; no native fatal/fallback becomes a zero.

    The native overlap solve starts on the signed CM interval. The nonnegative
    public floor applies afterward. A signed upper endpoint below that floor
    is retained for diagnosis and flagged as empty for physical integration.
    No nu1/nuMax overlap carries the native fatal disposition. The separate
    nuMin/nu2 rejection retains native upper-endpoint collapse.
    """
    x=jnp.asarray((*medium,residual_mass,energy));mi,mf,mt,ml,kf,er,mr,e=x
    if x.shape!=(8,):raise ValueError('Scalar regular medium, residual mass and energy required')
    finite=jnp.all(jnp.isfinite(x));u=jnp.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf
    valid=finite&(mi>0)&(mf>0)&(mt>0)&(ml>0)&(kf>0)&(mr>0)&(e>0)&(u>0)&(b>0)&(mt>u)
    ss=2*e*mt+mt*mt;root_s=jnp.sqrt(jnp.where(ss>0,ss,1.));enu=(ss-mt*mt)/(2*root_s);el=(ss+ml*ml-(mr+mf)**2)/(2*root_s)
    pl=jnp.sqrt(jnp.where(el>ml,el*el-ml*ml,1.))
    lo,hi=2*enu*(el-pl)-ml*ml,2*enu*(el+pl)-ml*ml
    radicand_root=-(jnp.sqrt(jnp.where(b>0,b,1.))-mf)**2
    valid &= ((el>ml)&(hi>lo)&(lo+ml*ml>0)&(lo>radicand_root)
              &jnp.isfinite(lo)&jnp.isfinite(hi))
    # Safe inactive state keeps rejected inputs out of root arithmetic. It
    # cannot acquire acceptance: the original valid flag controls all output.
    fallback=jnp.asarray((.94,.939,11.17,.105,.22,.025,10.25,2.))
    xx=jnp.where(valid,x,fallback);low=jnp.where(valid,lo,.001);high=jnp.where(valid,hi,2.)
    def minimum(_):
        def step(_,ab):
            a,bb=ab;m=(a+bb)/2;left=_slope1(xx,m)<0
            return jnp.where(left,m,a),jnp.where(left,bb,m)
        a,bb=jax.lax.fori_loop(0,80,step,(low,high));return (a+bb)/2
    qstar=jax.lax.cond(_slope1(xx,low)>=0,lambda _:low,lambda _:jax.lax.cond(_slope1(xx,high)<=0,lambda _:high,minimum,None),None)
    fmin=_gap1(xx,qstar);fl=_gap1(xx,low);fh=_gap1(xx,high);overlap=fmin<=0
    # Root branches use the same unsquared native equations. The minimizer
    # supplies a bracket only; implicit root AD has no bracket dependence.
    qlo=jax.lax.cond(overlap&(fl>0),lambda _:_root1(xx,low,qstar),lambda _:low,None)
    qhi=jax.lax.cond(overlap&(fh>0),lambda _:_root1(xx,qstar,high),lambda _:high,None)
    g0=_gap2(xx,qlo);g1=_gap2(xx,qhi);collapsed=(g0>0)&(g1>0)
    qlo=jax.lax.cond((g0>0)&(g1<=0),lambda _:_root2(xx,qlo,qhi),lambda _:jnp.where(collapsed,qhi,qlo),None)
    floored=jnp.maximum(qlo,0.)
    empty=collapsed|(qhi<=floored)
    tie=(fmin==0)|(fl==0)|(fh==0)|(g0==0)|(g1==0)|(qlo==0)|(qhi==0)
    accepted=valid&overlap&jnp.isfinite(qlo)&jnp.isfinite(qhi)
    return Q2Bounds(jnp.where(accepted,floored,jnp.nan),jnp.where(accepted,qhi,jnp.nan),
                    accepted,accepted&empty,accepted&tie,valid&~overlap)
