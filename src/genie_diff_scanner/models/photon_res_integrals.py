"""Developing regular finite-chart PhotonRES projections with live SF knots.

The cut and every table-knot surface move with the XML floor and energy.
No new physical cut is applied. Bins that reach the native denominator pole
or the outgoing-mass branch are explicitly unsupported in this first profile.
These are deterministic density integrals, not the stochastic native Integral.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import photon_res as density,high_energy_born as born
from .dis_integrals import _ordered_edges
from ..core.contracts import Prediction,Status


def nodes(spline,parameters,energy,*,hit_mass,outgoing_mass,outgoing_pdg,constants,
          n1_bounds=(-.5,.4),n2_bounds=(.3,.45),n1_order=8,n2_order=4):
    """Flattened n1/n2 nodes, dn1dn2 weights and validity/support flags.

    The support restriction is a declaration about the entire requested bin,
    never a replacement of an inconvenient native region by zero. An empty
    intersection with the actual XML cuts remains a physical zero.
    """
    if set(parameters)!=set(density.KEYS):raise ValueError('All three owning XML controls required')
    if any(type(x)is not int or x<2 for x in (n1_order,n2_order)):
        raise ValueError('Static quadrature orders >=2 required')
    if jnp.asarray(n1_bounds).shape!=(2,) or jnp.asarray(n2_bounds).shape!=(2,):
        raise ValueError('Two chart bounds required')
    if abs(outgoing_pdg) not in (11,13,15,211):raise NotImplementedError('Charged lepton/pion tag required')
    p=parameters;e,m,ml=map(jnp.asarray,(energy,hit_mass,outgoing_mass));a,b=map(jnp.asarray,(n1_bounds,n2_bounds))
    if e.ndim!=0 or m.ndim!=0 or ml.ndim!=0:raise ValueError('Scalar masses/energy required')
    valid=jnp.all(jnp.isfinite(jnp.asarray(tuple(p.values())+tuple(constants)+(e,m,ml))))
    valid &= jnp.all(jnp.isfinite(a))&jnp.all(jnp.isfinite(b))&(a[0]>=-1)&(a[1]<=1)&(a[1]>=a[0])&(b[0]>=0)&(b[1]<=1)&(b[1]>=b[0])
    valid &= (e>0)&(m>0)&(ml>0)&(p['Q2Grid-Min']>0)&(p['XGrid-Min']>0)&(p['XGrid-Min']<=1)&(p['Xsec-Wmin']>=0)&jnp.all(jnp.asarray(constants)>0)
    es=jnp.where(valid,e,1e5);ms=jnp.where(valid,m,.938);qs=jnp.where(valid,p['Q2Grid-Min'],1.)
    xmin=qs/(2*es*ms);span=-jnp.log(xmin);s=born.s_invariant(ms,es)
    arithmetic=jnp.isfinite(s)&jnp.isfinite(span)&(span>0)
    ss=jnp.where(arithmetic,s,1e5);sp=jnp.where(arithmetic,span,10.);xm=jnp.where(arithmetic,xmin,jnp.exp(-10.))
    cutoff=jnp.where(valid,p['XGrid-Min'],1e-8)
    if abs(outgoing_pdg)==211:cutoff=jnp.maximum(cutoff,jnp.where(valid,p['Xsec-Wmin'],2.)**2/ss)
    cut=(jnp.log(cutoff)-jnp.log(xm))/sp
    lo=jnp.maximum(b[0],cut);hi=b[1];nonempty=(hi>lo)&(a[1]>a[0])
    low_sr=jnp.exp(jnp.log(xm)+sp*lo)*ss
    regular=jnp.isfinite(low_sr)&(low_sr>ms*ms)&(low_sr>ml*ml)
    supported=arithmetic&(~nonempty|regular)
    opened=valid&supported&nonempty&spline.valid
    ll=jnp.where(opened,lo,.3);hh=jnp.where(opened,hi,.3)
    # Native spline zero-neighbor interpolation can be discontinuous at knots.
    # Interior Gaussian nodes plus live exact partitions retain both one-sided
    # limits and their boundary derivatives, including coincident XML cuts.
    knots=(jnp.log(spline.x)-jnp.log(xm))/sp
    offsets=jnp.asarray([-64.,-16.,-4.,-1.,0.,1.,4.,16.,64.])
    sr=constants.mass_w**2+offsets*constants.mass_w*constants.width_w
    resonance=(jnp.log(jnp.where(sr>0,sr/ss,xm))-jnp.log(xm))/sp
    edges=_ordered_edges(jnp.clip(jnp.concatenate((jnp.asarray([ll,hh]),knots,resonance)),ll,hh))
    z,w=np.polynomial.legendre.leggauss(n2_order);width=edges[1:]-edges[:-1]
    n2=edges[:-1,None]+width[:,None]*jnp.asarray((z+1)/2);w2=width[:,None]*jnp.asarray(w/2)
    z,w=np.polynomial.legendre.leggauss(n1_order);n1=a[0]+(a[1]-a[0])*jnp.asarray((z+1)/2);w1=(a[1]-a[0])*jnp.asarray(w/2)
    weights=jnp.where(opened,(w2[:,:,None]*w1).ravel(),0.)
    n1=jnp.broadcast_to(n1,n2.shape+(n1_order,)).ravel();n2=jnp.broadcast_to(n2[:,:,None],n2.shape+(n1_order,)).ravel()
    return jnp.where(weights!=0,n1,0.),jnp.where(weights!=0,n2,.5),weights,valid,supported


def prediction(tables,parameters,energy,*,target,hit_pdg,probe_pdg,outgoing_pdg,
               hit_mass,outgoing_mass,constants,assume_free_nucleon=False,
               n1_bounds=(-.5,.4),n2_bounds=(.3,.45),n1_order=8,n2_order=4):
    """Raw regular finite-chart integral in GeV⁻² with unknown numerical error."""
    if (hit_pdg,probe_pdg) not in tables:raise ValueError('Required photon structure-function asset missing')
    spline=tables[(hit_pdg,probe_pdg)]
    x,y,w,valid,supported=nodes(spline,parameters,energy,hit_mass=hit_mass,outgoing_mass=outgoing_mass,outgoing_pdg=outgoing_pdg,constants=constants,n1_bounds=n1_bounds,n2_bounds=n2_bounds,n1_order=n1_order,n2_order=n2_order)
    def evaluate(pair):
        r=density.prediction(tables,parameters,energy,*pair,target=target,hit_pdg=hit_pdg,probe_pdg=probe_pdg,outgoing_pdg=outgoing_pdg,hit_mass=hit_mass,outgoing_mass=outgoing_mass,constants=constants,assume_free_nucleon=assume_free_nucleon)
        return r.values[0],r.value_status[0]
    v,statuses=jax.lax.map(jax.checkpoint(evaluate),jnp.stack((x,y),axis=1),batch_size=128)
    active=w!=0;value=jnp.sum(jnp.where(active,v*w,0.));status=jnp.max(jnp.where(active,statuses,Status.OK))
    status=jnp.where(jnp.any(active&(statuses==Status.INVALID_INPUT)),Status.INVALID_INPUT,status)
    status=jnp.where(~spline.valid,Status.MISSING_ASSET,status)
    status=jnp.where(~supported,Status.UNSUPPORTED,status);status=jnp.where(~valid,Status.INVALID_INPUT,status)
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
