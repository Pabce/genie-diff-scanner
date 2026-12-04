"""Live momentum/occupancy partitions inside regular Smith--Moniz transfer.

Native kFQES_SM_lim chooses the greater of the angular minimum initial energy
and EF-nu, then converts that minimum energy to momentum. These exact cuts
retain both choices, including the zero-momentum cusp. No integration or
native total acceptance is implied by this helper.
"""
from typing import NamedTuple
import jax.numpy as jnp


class InnerSwitches(NamedTuple):
    cuts: object
    active: object
    valid: object
    tie: object


def inner_switches(medium,q2,nu_lower,nu_upper, *, signed_transfer=False):
    """Four possible cuts: zero momentum, occupancy floor, two branch joins.

    Scalar finite inputs require mi>binding, kF>0, q2>0 and nonnegative
    ordered transfer bounds. The regular profile requires a positive angular denominator. With
    signed_transfer, also partition at the pole and angular discriminant roots. An empty regular interval returns inactive cuts;
    malformed or unsupported arithmetic returns NaNs. Exact topology ties
    carry no ordinary two-sided derivative claim.
    """
    x=jnp.asarray((*medium,q2,nu_lower,nu_upper))
    if x.shape!=(9,):raise ValueError('Scalar medium, Q2 and transfer interval required')
    mi,mf,mt,ml,kf,er,q,lo,hi=x
    ef=jnp.sqrt(mi*mi+kf*kf);u=ef-er;kk=u*u-mf*mf
    den=ef*ef-kk
    valid=(jnp.all(jnp.isfinite(x))&(mi>er)&(mf>0)&(mt>0)&(ml>=0)
           &(kf>0)&(q>0)&(lo>=0)&(hi>=lo)&(u>0)&(den>0))
    if not signed_transfer:
        valid &= q+2*jnp.where(er>=0,lo,hi)*er-er*er>0
    safe=jnp.asarray((.939565413,.938272081,11.1748631,.1056583745,.221,.025,.01,.01,.04))
    xx=jnp.where(valid,x,safe);mi,mf,mt,ml,kf,er,q,a,b=xx
    ef=jnp.sqrt(mi*mi+kf*kf);u=ef-er;kk=u*u-mf*mf;den=ef*ef-kk
    floor=ef-mi
    zero=(q+mf*mf-(mi-er)**2)/(2*(mi-er))
    c=(kf*kf-kk-q)/2
    # At the occupancy/angular equality, final energy is U=EF-binding;
    # hence final momentum²=kk. kk<0 admits no physical branch join.
    root=jnp.sqrt(jnp.where(kk>0,kk*(c*c+den*q),1.))
    root=jnp.where(kk>=0,jnp.where(kk==0,0.,root),0.)
    minus=(ef*c-root)/den;plus=(ef*c+root)/den
    cuts=jnp.stack((zero,floor,minus,plus))
    physical=jnp.stack((zero>=floor,jnp.asarray(True),
                       (kk>=0)&(minus>=0)&(minus<=floor),
                       (kk>=0)&(plus>=0)&(plus<=floor)))
    interior=physical&(cuts>a)&(cuts<b)
    endpoint=jnp.any(physical&((cuts==a)|(cuts==b)))
    # Coincident zero/occupancy roots are physical topology boundaries; the
    # standalone occupancy floor is otherwise only a harmless extra panel.
    duplicate=jnp.any((cuts[:,None]==cuts[None,:])&interior[:,None]&interior[None,:]
                      &jnp.triu(jnp.ones((4,4),dtype=bool),1))
    ties=endpoint|duplicate|((kk==0)&jnp.any(interior[2:]))
    if signed_transfer:
        # Writing D=Q²+2*nu*er-er², the native angular denominator has
        # sign D and its discriminant has sign (D+(mi-mf)²)(D+(mi+mf)²).
        # Strictly open panels avoid evaluating the pole as an ordinate.
        levels=jnp.asarray([0.,-(mi-mf)**2,-(mi+mf)**2])
        boundaries=(er*er-q+levels)/jnp.where(er!=0.,2*er,1.)
        selected=(er!=0.)&(boundaries>a)&(boundaries<b)
        cuts=jnp.concatenate((cuts,boundaries))
        interior=jnp.concatenate((interior,selected))
    return InnerSwitches(jnp.where(valid,jnp.where(interior,cuts,a),jnp.nan),
                         valid&interior,valid,valid&ties)
