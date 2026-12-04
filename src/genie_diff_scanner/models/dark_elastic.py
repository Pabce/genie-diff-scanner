"""Developing AhrensDMEL free stationary nucleon density, GeV^-4.

Independent expression of GENIE's AhrensDMELPXSec (Berger/Andreopoulos).
All twenty owning XML reads are retained, including the inactive DMEL-Mp.
PDG masses are separate explicit inputs. Nuclear suppression and its provider
are deliberately a separate composition, never an implicit unit factor.
"""
import jax.numpy as jnp
from ..core.contracts import Prediction,Status

KEYS=('ZpCoupling','DarkLeftCharge','DarkRightCharge','DarkScalarCharge',
      'UpLeftCharge','UpRightCharge','DownLeftCharge','DownRightCharge',
      'StrangeLeftCharge','StrangeRightCharge','QEL-Ma','QEL-Mv','DMEL-Mp',
      'DMEL-Mpi','DMEL-Meta','AnomMagnMoment-P','AnomMagnMoment-N',
      'AxialVectorSpin-u','AxialVectorSpin-d','AxialVectorSpin-s')


def q2_limits(energy,*,hit_mass,dark_mass,q2_min=1e-4):
    """Native DarkQ2Lim_W for equal on-shell initial/recoil nucleon masses."""
    e,m,dm,cut=map(jnp.asarray,(energy,hit_mass,dark_mass,q2_min))
    s=m*m+2*m*e+dm*dm
    ecm=(s+dm*dm-m*m)/(2*jnp.sqrt(s))
    pcm=jnp.sqrt(jnp.maximum(0.,ecm*ecm-dm*dm))
    upper=(2*pcm)**2;lower=jnp.maximum(0.,cut)
    empty=upper<lower
    return jnp.where(empty,-1.,lower),jnp.where(empty,-1.,upper)


def form_factors(parameters,q2,*,hit_pdg,hit_mass):
    """Literal quark dipoles, including both pseudoscalar contributions."""
    if set(parameters)!=set(KEYS):raise ValueError('All twenty owning XML reads required')
    if hit_pdg not in (2212,2112):raise ValueError('Explicit proton/neutron required')
    p=parameters;q=jnp.asarray(q2);m=jnp.asarray(hit_mass);sign=1 if hit_pdg==2212 else -1
    uv=.5*(p['UpLeftCharge']+p['UpRightCharge']);ua=.5*(-p['UpLeftCharge']+p['UpRightCharge'])
    dv=.5*(p['DownLeftCharge']+p['DownRightCharge']);da=.5*(-p['DownLeftCharge']+p['DownRightCharge'])
    sa=.5*(-p['StrangeLeftCharge']+p['StrangeRightCharge'])
    vd=(1+q/p['QEL-Mv']**2)**2;ad=(1+q/p['QEL-Ma']**2)**2
    up=1.5+.5*sign;down=1.5-.5*sign;mp=p['AnomMagnMoment-P'];mn=p['AnomMagnMoment-N']
    geu=uv*up/vd;gmu=uv*(up*mp+down*mn)/vd
    ged=dv*down/vd;gmd=dv*(down*mp+up*mn)/vd
    au=ua*p['AxialVectorSpin-u' if sign>0 else 'AxialVectorSpin-d']/ad
    aa=da*p['AxialVectorSpin-d' if sign>0 else 'AxialVectorSpin-u']/ad
    pole3=4*m*m/(q+p['DMEL-Mpi']**2);pole0=4*m*m/(q+p['DMEL-Meta']**2)
    pu=.5*(pole3*(au-aa)+pole0*(au+aa));pd=.5*(-pole3*(au-aa)+pole0*(au+aa))
    ge=geu+ged;gm=gmu+gmd;fa=au+aa+sa*p['AxialVectorSpin-s']/ad;fp=pu+pd
    tau=q/(4*m*m)
    return jnp.stack(((ge+tau*gm)/(1+tau),(gm-ge)/(1+tau),fa,fp))


def raw_dq2(parameters,energy,q2,*,hit_pdg,probe_pdg,dark_mass,mediator_mass,
            hit_mass,velocity_mode=0):
    """Signed native free expression before the ordinary kinematic veto."""
    if probe_pdg not in (2000010000,-2000010000):raise NotImplementedError('Explicit dark particle/antiparticle branch required')
    if type(velocity_mode) is not int or velocity_mode not in (0,2):raise NotImplementedError('Only native fermion/scalar velocity modes0/2 are implemented')
    p=parameters;e,q,m,dm,mz=map(jnp.asarray,(energy,q2,hit_mass,dark_mass,mediator_mass))
    f1,f2,fa,fp=form_factors(p,q,hit_pdg=hit_pdg,hit_mass=m);t=q/(4*m*m);delta=dm*dm/(m*m)
    if velocity_mode==0:
        cv=.5*(p['DarkLeftCharge']+p['DarkRightCharge']);ca=.5*(-p['DarkLeftCharge']+p['DarkRightCharge']);v2=cv*cv;a2=ca*ca
        c=(a2+v2)*(f1*f1+f2*f2*t+fa*fa);b=8*ca*cv*t*fa*(f1+f2)
        al=16*a2*delta*(t*(fa-2*fp*t))**2
        a11=a2*(t-1)*(delta+t)+v2*t*(-delta+t-1)
        a22=-t*(a2*(t-1)*(delta+t)+v2*(delta+(t-1)*t))
        aaa=(1+t)*(a2*(delta+t)+v2*(t-delta))
        a12=2*t*(2*a2*(delta+t)-v2*(delta-2*t))
    else:
        s2=p['DarkScalarCharge']**2;c=s2*(f1*f1+f2*f2*t+fa*fa);b=0.;al=0.
        a11=-s2*t*(delta+t);a22=a11;aaa=-s2*(t+1)*(delta+t);a12=2*a11
    longitudinal=(m*m/(mz*mz)+.25/t)**2;smu=e/m-t
    normalization=p['ZpCoupling']**4*m*m/(4*jnp.pi*(e*e-dm*dm)*(q+mz*mz)**2)
    return normalization*(al*longitudinal+a11*f1*f1+a22*f2*f2+aaa*fa*fa+a12*f1*f2+(1 if probe_pdg>0 else -1)*b*smu+c*smu*smu)


def free_prediction(parameters,energy,q2,*,hit_pdg,probe_pdg,dark_mass,mediator_mass,
                    hit_mass,velocity_mode=0,q2_min=1e-4):
    """Ordinary native assume-free branch; nuclear target factors are absent.

    Q² support and the E>m threshold remain live. Raw derivative acceptance
    requires an external qualified profile; no clipping of negative densities.
    """
    if set(parameters)!=set(KEYS):raise ValueError('All twenty owning XML reads required')
    e,q,m,dm,mz,cut=map(jnp.asarray,(energy,q2,hit_mass,dark_mass,mediator_mass,q2_min))
    valid=jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values())+(e,q,m,dm,mz,cut))))
    valid &= (e>=0)&(q>=0)&(m>0)&(dm>0)&(mz>0)&(cut>=0)&(parameters['QEL-Ma']!=0)&(parameters['QEL-Mv']!=0)
    se,sm,sd=jnp.where(valid,e,1.),jnp.where(valid,m,1.),jnp.where(valid,dm,.1)
    lo,hi=q2_limits(se,hit_mass=sm,dark_mass=sd,q2_min=jnp.where(valid,cut,1e-4))
    active=valid&(e>dm)&(lo>=0)&(q>=lo)&(q<=hi)
    safe={k:jnp.where(active,v,1.) for k,v in parameters.items()}
    value=raw_dq2(safe,jnp.where(active,e,2.),jnp.where(active,q,.1),hit_pdg=hit_pdg,probe_pdg=probe_pdg,
        dark_mass=jnp.where(active,dm,.1),mediator_mass=jnp.where(active,mz,.3),hit_mass=jnp.where(active,m,.938),velocity_mode=velocity_mode)
    value=jnp.where(active,value,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~active,Status.PHYSICAL_ZERO,
        jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))
    boundary=active&((q==lo)|(q==hi))
    gradient=jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status))
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],gradient[None],jnp.full((1,),jnp.nan))
