"""Live real-Lindhard logarithm interfaces for stationary Nieves kinematics.

For recoil transfer u, T=|q|²-u²=2 mi u+mi²-mf². A logarithm factor
EF+sigma*u ± sqrt(M²+(kF±|q|)²) vanishes at a root of
(2 sigma EF u-T)²=4 kF²(u²+T). Both signs of the logarithm factors are retained; negative EF+sigma*u
is not an extraneous root because the native logs contain both signs. These
cuts change quadrature only.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp

class Interfaces(NamedTuple):
    cuts:object
    roots:object
    active:object
    valid:object
    boundary:object


def _root_data(coefficients):
    a,b,c=coefficients
    discriminant=b*b-4*a*c
    quadratic=(a!=0)&(discriminant>=0)
    linear=(a==0)&(b!=0)
    root=jnp.sqrt(jnp.where(quadratic,discriminant,1.))
    q=-.5*(b+jnp.copysign(root,b))
    first=q/jnp.where(a!=0,a,1.)
    second=c/jnp.where(q!=0,q,1.)
    second=jnp.where(q==0,-b/jnp.where(a!=0,2*a,1.),second)
    values=jnp.stack((jnp.where(linear,-c/jnp.where(b!=0,b,1.),first),second))
    present=jnp.stack((quadratic|linear,quadratic))
    return jnp.where(present,values,0.),present,discriminant


@jax.custom_jvp
def _roots(coefficients):return _root_data(coefficients)[0]


@_roots.defjvp
def _roots_jvp(primals,tangents):
    (coefficients,),(tangent,)=primals,tangents
    roots,present,_=_root_data(coefficients);a,b,_=coefficients;da,db,dc=tangent
    slope=2*a*roots+b
    # Repeated physical roots are topology boundaries, reported by interfaces.
    regular=present&(slope!=0)
    derivative=-(da*roots*roots+db*roots+dc)/jnp.where(regular,slope,1.)
    return roots,jnp.where(regular,derivative,0.)


def interfaces(low,high,initial_mass,final_mass,kf,mean_mass):
    """Simple Fermi-surface logarithm zeros strictly inside [low,high].

    Inactive cuts share the lower endpoint and its tangent. Repeated roots and
    endpoint coincidences remain explicit unqualified derivative boundaries.
    Other RPA interfaces (Delta width/complex expansion and veto) are separate.
    """
    values=jnp.asarray((low,high,initial_mass,final_mass,kf,mean_mass))
    if values.shape!=(6,):raise ValueError('Scalar interval, masses and symmetric Fermi momentum required')
    valid=jnp.all(jnp.isfinite(values))&(high>=low)&(low>=0)&(initial_mass>0)&(final_mass>0)&(kf>0)&(mean_mass>0)
    lo,hi,mi,mf,k,m=jnp.where(valid,values,jnp.asarray((0.,1.,.94,.939,.25,.9395)))
    ef=jnp.sqrt(m*m+k*k);a=2*mi;b=mi*mi-mf*mf
    sign=jnp.asarray((-1.,1.));linear=2*sign*ef-a
    coefficients=jnp.stack((linear*linear-4*k*k,-2*b*linear-4*k*k*a,jnp.full_like(sign,b*b-4*k*k*b)),axis=1)
    root=jax.vmap(_roots)(coefficients)
    _,present,discriminant=jax.vmap(_root_data)(coefficients)
    transfer=a*root+b
    physical=present&(root>=0)&(transfer>0)
    inside=physical&(root>lo)&(root<hi)
    tie=jnp.any(physical&((root==lo)|(root==hi)|((discriminant==0)[:,None])))
    cuts=jnp.sort(jnp.where(inside,root,lo).reshape(-1))
    return Interfaces(jnp.where(valid,cuts,jnp.nan),jnp.where(valid,root,jnp.nan),valid&inside,valid,valid&tie)
