"""Developing Q2 cuts where inner Smith--Moniz joins reach transfer endpoints.

This module only partitions the existing law. Its complete monotonic brackets
and simple-root derivatives do not qualify a total or exact topology ties.
"""
from functools import partial
import jax
import jax.numpy as jnp
from . import nuclear_smith_moniz_q2 as qgeometry
from . import nuclear_smith_moniz_total_geometry as outer


def _occupancy(x,q,plus):
    mi,mf,mt,ml,kf,er,mr,e=x
    ef=jnp.sqrt(mi*mi+kf*kf);u=ef-er;kk=u*u-mf*mf
    k=jnp.sqrt(jnp.where(kk>0,kk,1.));d=ef*ef-kk;a=(q+mi*mi-d)/2;s=jnp.sqrt(a*a+d*q)
    sign=1 if plus else -1
    value=(-ef*a+sign*k*s)/d
    slope=(-ef+sign*k*(a+d)/s)/(2*d)
    return value,slope


def _gap(x,q,kind):
    value,_=_occupancy(x,q,kind in (1,3));mi,mf,mt,ml,kf,er,mr,e=x
    endpoint=((mr+mf)**2+q-mt*mt)/(2*mt) if kind<2 else e*q/(q+ml*ml)-(q+ml*ml)/(4*e)
    return value-endpoint


def _slope(x,q,kind):
    _,value=_occupancy(x,q,kind in (1,3));mi,mf,mt,ml,kf,er,mr,e=x
    endpoint=1/(2*mt) if kind<2 else e*ml*ml/(q+ml*ml)**2-1/(4*e)
    return value-endpoint


@partial(jax.custom_jvp,nondiff_argnums=(3,))
def _root(x,lo,hi,kind):
    return qgeometry._bisect(lambda y,q:_gap(y,q,kind),x,lo,hi)


@_root.defjvp
def _root_jvp(kind,primals,tangents):
    x,lo,hi=primals;tx,_,_=tangents;q=_root(x,lo,hi,kind)
    return q,-jax.jvp(lambda y:_gap(y,q,kind),(x,),(tx,))[1]/_slope(x,q,kind)


def _occupancy_cuts(x,lo,hi,kind):
    gap=lambda y,q:_gap(y,q,kind);slope=lambda y,q:_slope(y,q,kind)
    if kind==0:edges=jnp.stack((lo,hi))  # strictly decreasing
    elif kind in (1,2):  # strictly concave or strictly convex, respectively
        critical,has=outer._bracket_root(slope,x,lo,hi)
        edges=jnp.stack((lo,jnp.where(has,critical,lo),hi))
    else:
        mi,mf,mt,ml,kf,er,mr,e=x;ef=jnp.sqrt(mi*mi+kf*kf);kk=(ef-er)**2-mf*mf;d=ef*ef-kk
        # Algebraic curvature substitution only; this is not a different
        # physical target or density. Final gap/root uses the original x.
        fake=jnp.stack((jnp.sqrt(d),mi,mt,ml,jnp.sqrt(kk),jnp.asarray(0.),mr,e))
        curvature=outer._curvature_cuts(fake,lo,hi)
        pieces=jnp.concatenate((jnp.atleast_1d(lo),curvature,jnp.atleast_1d(hi)))
        def critical(pair):
            q,has=outer._bracket_root(slope,x,*pair)
            return jnp.where(has&(q>lo)&(q<hi),q,lo)
        criticals=jax.lax.map(critical,jnp.stack((pieces[:-1],pieces[1:]),axis=1))
        edges=jnp.concatenate((jnp.atleast_1d(lo),jnp.sort(criticals),jnp.atleast_1d(hi)))
    cuts,active,tie=outer._physical_cuts(gap,slope,lambda y,a,b:_root(y,a,b,kind),x,edges,lo,hi)
    values=jax.vmap(lambda q:_occupancy(x,q,kind in (1,3))[0])(cuts)
    floor=jnp.sqrt(x[0]*x[0]+x[4]*x[4])-x[0]
    active &= (values>=0)&(values<=floor)&(cuts+2*values*x[5]-x[5]*x[5]>0)
    endpoint_values=jnp.stack((_occupancy(x,lo,kind in (1,3))[0],_occupancy(x,hi,kind in (1,3))[0]))
    endpoint_q=jnp.stack((lo,hi))
    endpoint=jnp.any(jnp.stack((gap(x,lo)==0,gap(x,hi)==0))&(endpoint_values>=0)&(endpoint_values<=floor)&(endpoint_q+2*endpoint_values*x[5]-x[5]*x[5]>0))
    return jnp.where(active,cuts,lo),active,(tie&active)|endpoint


def _lepton_line_roots(slope,intercept,x):
    """Exact line/lepton intersection, multiplying only positive q+ml²."""
    e=x[7];d=x[3]*x[3]
    aa=slope+1/(4*e);bb=slope*d+intercept+d/(2*e)-e;cc=intercept*d+d*d/(4*e)
    discriminant=bb*bb-4*aa*cc
    root=jnp.sqrt(jnp.where(discriminant>0,discriminant,1.))
    root=jnp.where(discriminant>=0,jnp.where(discriminant==0,0.,root),0.)
    t=-.5*(bb+jnp.where(bb>=0,root,-root))
    first=t/aa;second=jnp.where(t!=0,cc/jnp.where(t!=0,t,1.),first)
    return jnp.stack((first,second)),jnp.full((2,),discriminant>=0),discriminant==0


def endpoint_switches(medium,residual_mass,energy,q_lower,q_upper):
    """Sixteen possible live cuts, with inactive entries sharing q_lower.

    The profile is scalar, regular, positive-Q2, positive masses/kF and
    mi>binding>=0. Occupancy-join intersections require U²>mf²; otherwise
    only the zero-momentum and numerical floor cuts remain. Exact root
    tangencies, endpoint coincidences and physical root collisions are ties.
    """
    x=jnp.asarray((*medium,residual_mass,energy));lo=jnp.asarray(q_lower);hi=jnp.asarray(q_upper)
    if x.shape!=(8,) or lo.ndim or hi.ndim:raise ValueError('Scalar regular medium and Q2 interval required')
    mi,mf,mt,ml,kf,er,mr,e=x;ef=jnp.sqrt(mi*mi+kf*kf);u=ef-er;kk=u*u-mf*mf
    valid=(jnp.all(jnp.isfinite(x))&jnp.isfinite(lo)&jnp.isfinite(hi)&(mi>er)&(er>=0)
           &(mf>0)&(mt>u)&(u>0)&(ml>0)&(kf>0)&(mr>0)&(e>0)&(lo>0)&(hi>lo))
    safe=jnp.asarray((.939565413,.938272081,11.1748631,.1056583745,.221,.025,10.2540193,8.))
    xx=jnp.where(valid,x,safe);a=jnp.where(valid,lo,.00001);b=jnp.where(valid,hi,20.)
    mi,mf,mt,ml,kf,er,mr,e=xx;ef=jnp.sqrt(mi*mi+kf*kf);kk=(ef-er)**2-mf*mf
    def occupation(_):
        parts=[_occupancy_cuts(xx,a,b,kind) for kind in range(4)]
        return tuple(jnp.concatenate([p[i] for p in parts]) for i in range(3))
    oc,om,ot=jax.lax.cond(kk>0,occupation,lambda _:(jnp.full((9,),a),jnp.zeros(9,dtype=bool),jnp.zeros(9,dtype=bool)),None)
    floor=ef-mi;za=1/(2*(mi-er));zb=(mf*mf-(mi-er)**2)*za
    nuclear_intercept=((mr+mf)**2-mt*mt)/(2*mt)
    zero_n=(nuclear_intercept-zb)/(za-1/(2*mt));floor_n=(floor-nuclear_intercept)*2*mt
    zero_l,zero_real,zero_tie=_lepton_line_roots(za,zb,xx)
    floor_l,floor_real,floor_tie=_lepton_line_roots(0.,floor,xx)
    activation=(floor-zb)/za
    other=jnp.concatenate((jnp.atleast_1d(zero_n),zero_l,jnp.atleast_1d(activation),jnp.atleast_1d(floor_n),floor_l))
    allowed=jnp.concatenate((jnp.atleast_1d(za*zero_n+zb>=floor),zero_real&(za*zero_l+zb>=floor),jnp.asarray([True,True]),floor_real))
    inside=allowed&jnp.isfinite(other)&(other>a)&(other<b)
    endpoint=jnp.any(allowed&((other==a)|(other==b)))
    cuts=jnp.concatenate((oc,jnp.where(inside,other,a)));active=jnp.concatenate((om,inside))
    duplicate=jnp.any((cuts[:,None]==cuts[None,:])&active[:,None]&active[None,:]&jnp.triu(jnp.ones((16,16),dtype=bool),1))
    valid &= jnp.all(jnp.isfinite(cuts))
    tie=jnp.any(ot)|endpoint|duplicate|zero_tie|floor_tie|(kk==0)
    return outer.Switches(jnp.where(valid,cuts,jnp.nan),valid&active,valid,valid&tie)
