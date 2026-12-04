"""Finite W/Q² projections of the ordinary stationary dark-DIS xy density.

No owning DMDISXSec total semantics are imported. The equal incoming/outgoing
mass angular domain is inverted analytically; all numerical panel endpoints,
BY inverses, independent PDF floors and ROOT triangle crossings remain live.
Fixed external PDF assets and profile-specific numerical qualification apply.
"""
import jax
import jax.numpy as jnp
import numpy as np
from ..assets.grv98 import diagonal_crossings
from ..core.contracts import Prediction,Status
from . import dark_dis,dis_structure
from .dis_integrals import _ordered_edges,inverse_scaling,effective_pdf_q


def maximum_w_squared(energy,q2,*,hit_mass,dark_mass):
    """Largest W² at fixed spacelike Q² for equal massive dark leptons.

    Use the rationalized smaller root for the outgoing CM energy. This avoids
    subtracting nearly equal terms when the fixed dark mass is small.
    """
    e,m,d,q=map(jnp.asarray,(energy,hit_mass,dark_mass,q2))
    s=m*m+2*m*e+d*d;root=jnp.sqrt(jnp.maximum(s,1e-300))
    e1=(s+d*d-m*m)/(2*root);p1=jnp.sqrt(jnp.maximum(0.,e1*e1-d*d))
    t=q+2*d*d;rad=jnp.sqrt(jnp.maximum(0.,q*(q+4*d*d)))
    den=2*(t*e1+p1*rad)
    e3=(t*t+4*p1*p1*d*d)/jnp.where(den>0,den,1.)
    return s+d*d-2*root*e3


def nodes(grid,parameters,energy,*,hit_mass,dark_mass,neutron_mass,
          photon_test_mass,epsilon,w_bounds,q2_bounds,q_order=6,x_order=6,
          log_panels=4,q2_min=1e-4):
    """Return x,y and exact dxdy weights, plus a finite-input domain flag.

    W/Q² bin boundaries intersect the exact native massive support. At each Q²
    the x panels include every BY-inverted PDF knot and ROOT triangle diagonal.
    Outer panels include both native angular/bin intersections, every PDF Q²
    knot, both independent PDF floors, F1/F2 and Whitlow boundaries. Exact
    duplicate continuous-density edges share their tangents without smoothing.
    """
    if type(q_order) is not int or type(x_order) is not int or min(q_order,x_order)<2:raise ValueError('Static orders must be integers >=2')
    if type(log_panels) is not int or log_panels<1:raise ValueError('Positive static log panel count required')
    if len(w_bounds)!=2 or len(q2_bounds)!=2:raise ValueError('Two finite W/Q² bin endpoints required')
    e,m,d=map(jnp.asarray,(energy,hit_mass,dark_mass));wb=jnp.asarray(w_bounds);qb=jnp.asarray(q2_bounds)
    valid=jnp.all(jnp.isfinite(jnp.asarray((e,m,d,neutron_mass,photon_test_mass,epsilon,q2_min))))&(e>=0)&(m>0)&(d>0)&(neutron_mass>0)&(photon_test_mass>=0)&(epsilon>=0)&(q2_min>0)
    valid &= jnp.all(jnp.isfinite(wb))&jnp.all(jnp.isfinite(qb))&(wb[0]>0)&(wb[1]>=wb[0])&(qb[0]>0)&(qb[1]>=qb[0])
    es=jnp.where(valid&(e>d),e,20.);ms=jnp.where(valid,m,.94);ds=jnp.where(valid,d,.1)
    wl,wh,_,_=dark_dis.support_limits(es,wb[0],hit_mass=ms,dark_mass=ds,neutron_mass=neutron_mass,photon_test_mass=photon_test_mass,epsilon=epsilon,q2_min=q2_min)
    wl=jnp.maximum(wl,wb[0]);wh=jnp.minimum(wh,wb[1])
    _,_,ql,qh=dark_dis.support_limits(es,wl,hit_mass=ms,dark_mass=ds,neutron_mass=neutron_mass,photon_test_mass=photon_test_mass,epsilon=epsilon,q2_min=q2_min)
    ql=jnp.maximum(ql,qb[0]);qh=jnp.minimum(qh,qb[1]);opened=valid&(e>d)&(wh>wl)&(qh>ql)&(ql>0)
    ql=jnp.where(opened,ql,1.);qh=jnp.where(opened,qh,1.)
    _,_,whlo,whhi=dark_dis.support_limits(es,wh,hit_mass=ms,dark_mass=ds,neutron_mass=neutron_mass,photon_test_mass=photon_test_mass,epsilon=epsilon,q2_min=q2_min)
    sp,pp=parameters['structure'],parameters['pdf']
    logarithmic=jnp.geomspace(ql,qh,log_panels+1)
    cuts=jnp.concatenate((jnp.asarray([ql,qh,whlo,whhi,sp['PDF-Q2min'],pp['PDF-Q2min'],sp['LowQ2CutoffF1F2'],.35,.8]),logarithmic[1:-1],grid.q2))
    qe=_ordered_edges(jnp.clip(cuts,ql,qh));dq=jnp.log(qe[1:]/qe[:-1])
    qn,qw=np.polynomial.legendre.leggauss(q_order);xn,xw=np.polynomial.legendre.leggauss(x_order)
    q=(qe[:-1,None]*jnp.exp(dq[:,None]*jnp.asarray((qn+1)/2))).ravel()
    qweight=(q.reshape(-1,q_order)*dq[:,None]*jnp.asarray(qw/2)).ravel()
    top=jnp.minimum(wh*wh,maximum_w_squared(es,q,hit_mass=ms,dark_mass=ds))
    lo=q/(jnp.maximum(top-ms*ms+q,1e-300));hi=q/jnp.maximum(wl*wl-ms*ms+q,1e-300)
    inner=opened&(top>wl*wl)&(hi>lo)&(lo>0)&(hi<=1)
    lo=jnp.where(inner,lo,.2);hi=jnp.where(inner,hi,.2)
    def partition(qq,a,b):
        lookup=effective_pdf_q(pp,qq,'BYPDF',sp['PDF-Q2min'])
        knots=jnp.concatenate((grid.x,diagonal_crossings(grid,lookup)))
        cuts=jnp.concatenate((jnp.asarray([a,b,.75]),inverse_scaling(sp,knots,qq,'BY')))
        return _ordered_edges(jnp.clip(cuts,a,b))
    edges=jax.vmap(partition)(q,lo,hi);dx=edges[:,1:]-edges[:,:-1]
    x=edges[:,:-1,None]+dx[:,:,None]*jnp.asarray((xn+1)/2)
    y=q[:,None,None]/(2*ms*es*x)
    weights=qweight[:,None,None]*dx[:,:,None]*jnp.asarray(xw/2)/(2*ms*es*x)
    return x.ravel(),y.ravel(),jnp.where(inner[:,None,None],weights,0.).ravel(),valid


def integral(grid,parameters,energy,*,w_bounds,q2_bounds,q_order=6,x_order=6,
             log_panels=4,**options):
    """Finite GeV^-2 integral; numerical/gradient certification is separate.

    The supported provider is ordinary BY/BYPDF with its native process-vetoed
    charm child. No nuclear motion or inferred owning total is supported. Zero
    support and malformed parameters retain distinct Prediction statuses.
    """
    if options.get('model','BY')!='BY' or options.get('pdf_model','BYPDF')!='BYPDF':raise NotImplementedError('This finite profile requires ordinary BY/BYPDF')
    geometry={k:options[k] for k in ('hit_mass','dark_mass','neutron_mass','photon_test_mass','epsilon')}
    if 'q2_min' in options:geometry['q2_min']=options['q2_min']
    x,y,weights,valid=nodes(grid,parameters,energy,w_bounds=w_bounds,q2_bounds=q2_bounds,q_order=q_order,x_order=x_order,log_panels=log_panels,**geometry)
    # Validate the complete owning/provider schema even for empty support.
    witness=dark_dis.prediction(grid,parameters,energy,.2,.2,**options)
    valid &= witness.value_status[0]!=Status.INVALID_INPUT
    xx=jnp.where(weights!=0,x,.2);yy=jnp.where(weights!=0,y,.2)
    def point(z):
        child=dark_dis.prediction(grid,parameters,energy,z[0],z[1],**options)
        return child.values[0],child.value_status[0]
    values,child_status=jax.lax.map(jax.checkpoint(point),jnp.stack((xx,yy),axis=1),batch_size=128)
    required_status=jnp.max(jnp.where(weights!=0,child_status,Status.OK))
    required_status=jnp.maximum(required_status,jnp.where(witness.value_status[0]>Status.PHYSICAL_ZERO,witness.value_status[0],Status.OK))
    value=jnp.sum(jnp.where(weights!=0,values*weights,0.))
    finite=jnp.all(jnp.isfinite(values))&jnp.isfinite(value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(required_status>Status.PHYSICAL_ZERO,required_status,jnp.where(~finite,Status.NONCONVERGED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    value=jnp.where(valid&finite&(status<=Status.PHYSICAL_ZERO),value,jnp.nan)
    return Prediction(value[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.full((1,),jnp.nan))
