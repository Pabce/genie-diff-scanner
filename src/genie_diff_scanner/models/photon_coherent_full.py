"""PhotonCOH positive physical chart with stable end-point invariants."""
import jax
import jax.numpy as jnp
import numpy as np

from . import high_energy_born as born, photon_born
from .photon_coherent_integrals import propagator_complement
from .photon_coherent_stable import woods_saxon_squared
from ..core.contracts import Prediction, Status

PANELS=((0.,.01,.03,.07,.15,.3,.5,1.),(0.,.1,.25,.5,1.))


def threshold(target, probe_pdg, constants):
    c=constants
    mass=target.Z*c.proton_mass+(target.A-target.Z)*c.neutron_mass
    ml={12:c.electron_mass,14:c.muon_mass,16:c.tau_mass}.get(abs(probe_pdg),0.)
    total=c.born.mass_w+ml
    return mass,ml,total+total**2/(2*mass)


def _s_bounds(e,m,ml,mw,opening):
    mass2=m*m
    t2=(ml+mw)**2
    b=2*e*m
    delta=(e-opening)*(2*m)
    root=jnp.sqrt(delta)*jnp.sqrt(delta+4*m*(ml+mw))
    ratio=e/(2*e+m)
    sum_hi=t2+b+root
    high=ratio*sum_hi
    low=ratio*(4*t2*(b+mass2)/sum_hi)
    logs=jnp.log1p(2*ratio*root/low)
    return b,low,high,logs


def _q_bounds(s_limits,n2,m):
    b,low,high,logs=s_limits
    mass2=m*m
    s12=low*jnp.exp(logs*n2)
    below=low*jnp.expm1(logs*n2)
    above=-high*jnp.expm1(-logs*(1-n2))
    # Factoring the Q² interval discriminant avoids a subtraction of
    # nearly equal Q² bounds at either s12 endpoint.
    logq=jnp.log1p((b+mass2)/mass2*(below/s12)*(above/s12))
    qlow=(s12/b)*(s12/(b-s12))*mass2
    return s12,qlow,logs,logq


def _chart(s_limits,q_limits,n3,ml,mw):
    b=s_limits[0]
    s12,qlow,logs,logq=q_limits
    t2=(ml+mw)**2
    q2=qlow*jnp.exp(logq*n3)
    gap=q2*jnp.expm1(logq*(1-n3))
    s=t2+gap
    lam=(gap/s)*((gap+4*ml*mw)/s)
    a=s12/2*(1+(mw*mw-ml*ml)/s)
    slope=s12/2*jnp.sqrt(lam)
    trans=(1-s12/b)*(-jnp.expm1(-logq*n3))
    return s12,q2,s,a,slope,logs,logq,trans


def _form(q,r,diffuseness):
    pa=jnp.pi*diffuseness
    x,y=pa*q,r*q
    def small():
        xx,yy=x*x,y*y
        xc=pa*pa*(1/3+xx*(-1/45+xx*(2/945-xx/4725)))
        sinc=1+yy*(-1/6+yy*(1/120+yy*(-1/5040+yy/362880)))
        sc=r*r*(1/3+yy*(-1/30+yy*(1/840-yy/45360)))
        x_over_sinh=1+xx*(-1/6+xx*(7/360+xx*(-31/15120+xx*127/604800)))
        return (3*x_over_sinh*(xc*sinc+sc)/(r*r+pa*pa))**2
    return jax.lax.cond(jnp.maximum(x,y)<.01,small,
                        lambda:woods_saxon_squared(q,r,diffuseness))


def _density(e,s12,q2,a,slope,logs,logq,trans,n1,target,c,ml):
    s13=a-slope*n1
    mt=photon_born.transverse(s12,s13,q2,ml*ml,constants=c.born)*trans
    mass=target.Z*c.proton_mass+(target.A-target.Z)*c.neutron_mass
    longitudinal=photon_born.longitudinal(s12,s13,q2,ml*ml,constants=c.born)
    longitudinal *= (1-s12/(4*e*mass))**2
    phase=(slope/s12)/16/jnp.pi**2/s12*logq*logs
    factor=jnp.real(born.couplings(c.born).alpha)*target.Z**2
    factor *= _form(jnp.sqrt(q2),1.126*c.fermi_unit*target.A**(1/3),.523*c.fermi_unit)
    return (mt+longitudinal)*phase*factor


def _finish(value, valid):
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.NONCONVERGED,
                     jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],
                      status[None],jnp.full((1,),jnp.nan))


def point(parameters, energy,n1,n2,n3, *,target,probe_pdg,constants,assume_free_nucleon=False):
    if parameters:
        raise ValueError('PhotonCOH has no continuous owning XML controls')
    m,ml,opening=threshold(target,probe_pdg,constants)
    e,a,b,c=map(jnp.asarray,(energy,n1,n2,n3))
    valid=(jnp.all(jnp.isfinite(jnp.asarray([e,a,b,c])))&(e>0)&(abs(a)<=1)&
           (b>=0)&(b<=1)&(c>=0)&(c<=1))
    def active():
        s_limits=_s_bounds(e,m,ml,constants.born.mass_w,opening)
        q_limits=_q_bounds(s_limits,b,m)
        s12,q2,_,mid,slope,logs,logq,trans=_chart(s_limits,q_limits,c,ml,constants.born.mass_w)
        return _density(e,s12,q2,mid,slope,logs,logq,trans,a,target,constants,ml)
    value=jax.lax.cond(valid&(e>opening)&(b>0)&(b<1)&(c<1)&(target.Z>0),active,lambda:jnp.asarray(0.))
    return _finish(value,valid)




def _panels(edges,order,*,threshold_map=False):
    z,w=np.polynomial.legendre.leggauss(order)
    a,b=edges[:-1,None],edges[1:,None]
    u=jnp.broadcast_to(jnp.asarray((z+1)/2),(len(edges)-1,order))
    weights=jnp.broadcast_to(jnp.asarray(w/2),u.shape)
    if threshold_map:
        near_lo=(a==edges[0])&(b>a)
        near_hi=(b==edges[-1])&(b>a)&~near_lo
        weights *= jnp.where(near_lo,2*u,jnp.where(near_hi,2*(1-u),1.))
        u=jnp.where(near_lo,u*u,jnp.where(near_hi,u*(2-u),u))
    return (a+(b-a)*u).ravel(),((b-a)*weights).ravel()


def prediction(parameters, energy, *,target,probe_pdg,constants,assume_free_nucleon=False,
               bounds=((-1.,1.),(0.,1.),(0.,1.)),orders=(24,12,12)):
    if parameters:
        raise ValueError('PhotonCOH has no continuous owning XML controls')
    if len(orders)!=3 or any(type(n) is not int or n<2 for n in orders):
        raise ValueError('Three static Gaussian orders >=2 required')
    m,ml,opening=threshold(target,probe_pdg,constants)
    e=jnp.asarray(energy)
    b=jnp.asarray(bounds)
    if b.shape!=(3,2):
        raise ValueError('Three ordered chart intervals required')
    valid=(jnp.isfinite(e)&(e>0)&jnp.all(jnp.isfinite(b))&
           jnp.all(b[:,1]>=b[:,0])&jnp.all(b[:,0]>=jnp.asarray([-1.,0.,0.]))&jnp.all(b[:,1]<=1.))
    mw=constants.born.mass_w
    pa=jnp.pi*.523*constants.fermi_unit
    # Keep both the coherent screening region and the full tail. Each edge
    # is a quadrature partition, never an integration cutoff.
    q_scales=(jnp.asarray([.125,.5,1.,2.,4.,8.,16.,32.])/pa)**2

    def integrate(sl):
        beam,slow,_,ls=sl
        s_relative=b[1,0]+(b[1,1]-b[1,0])*jnp.asarray(PANELS[0])
        r=q_scales/(m*m)
        s_at_qscale=beam*(2*jnp.sqrt(r)/(jnp.sqrt(r+4)+jnp.sqrt(r)))
        s_scale=jnp.log(s_at_qscale/slow)/ls
        s_edges=jnp.sort(jnp.clip(jnp.concatenate((s_relative,s_scale)),b[1,0],b[1,1]))
        x2,w2=_panels(s_edges,orders[1],threshold_map=True)

        az,aw=np.polynomial.legendre.leggauss(orders[0])
        u=jnp.asarray((az+1)/2)
        wa=jnp.asarray(aw/2)

        def over_s(n2):
            ql=_q_bounds(sl,n2,m)
            _,qlow,_,lq=ql
            q_relative=b[2,0]+(b[2,1]-b[2,0])*jnp.asarray(PANELS[1])
            q_scale=(jnp.log(q_scales)-jnp.log(qlow))/jnp.where(lq>0,lq,1.)
            q_edges=jnp.sort(jnp.clip(jnp.concatenate((q_relative,q_scale)),b[2,0],b[2,1]))
            x3,w3=_panels(q_edges,orders[2])

            def over_q(n3):
                s12,q2,s,a,slope,logs,logq,trans=_chart(sl,ql,n3,ml,mw)
                def integrate_angles():
                    center=ml*ml-mw*mw+a
                    # D and s12-D are both positive. Log maps from both
                    # endpoints resolve either propagator even at high s12.
                    pivot=jnp.clip((center-s12/2)/slope,b[0,0],b[0,1])
                    d_forward=propagator_complement(s,q2,ml,mw,center,slope)
                    d_backward=propagator_complement(s,q2,mw,ml,s12-center,slope)
                    df=d_forward+slope*(1-b[0,1])
                    db=d_backward+slope*(1+b[0,0])
                    def one_side(edge,width,d,sign):
                        ratio=slope*width/d
                        span=jnp.log1p(ratio)
                        frac=jnp.where(ratio>0,jnp.expm1(span*u)/ratio,u)
                        n1=edge+sign*width*frac
                        jac=jnp.where(ratio>0,jnp.exp(span*u)*span/ratio,1.)
                        v=_density(e,s12,q2,a,slope,logs,logq,trans,n1,target,constants,ml)
                        return width*jnp.sum(wa*v*jac)
                    return (one_side(b[0,0],pivot-b[0,0],db,1.)+
                            one_side(b[0,1],b[0,1]-pivot,df,-1.))
                valid=jnp.all(jnp.isfinite(jnp.asarray([s12,q2,s,a,slope,logs,logq,trans])))
                value=jax.lax.cond(valid&(slope>0)&(logq>0),integrate_angles,lambda:jnp.asarray(0.))
                return jnp.where(valid,value,jnp.nan)

            v3=jax.lax.map(lambda row:jax.lax.cond(row[1]>0,lambda:over_q(row[0]),lambda:jnp.asarray(0.)),
                           jnp.stack((x3,w3),axis=1))
            return jnp.sum(v3*w3)

        v2=jax.lax.map(lambda row:jax.lax.cond(row[1]>0,lambda:over_s(row[0]),lambda:jnp.asarray(0.)),
                       jnp.stack((x2,w2),axis=1))
        return jnp.sum(v2*w2)

    def active():
        limits=_s_bounds(e,m,ml,mw,opening)
        ready=jnp.all(jnp.isfinite(jnp.asarray(limits)))&(limits[1]>0)&(limits[3]>0)
        return jax.lax.cond(ready,lambda:integrate(limits),lambda:jnp.asarray(jnp.nan))

    value=jax.lax.cond(valid&(e>opening)&(target.Z>0)&jnp.all(b[:,1]>b[:,0]),active,lambda:jnp.asarray(0.))
    return _finish(value,valid)
