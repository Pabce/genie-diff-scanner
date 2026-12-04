"""Developing literal nuclear/deuterium Bosted dependencies; unqualified.

GENIE b230cbdd BostedChristyEMPXSec.cxx (Igor Kakorin / GENIE,
Christy--Bosted fits). The native discrete smearing tables are explicit inputs;
this is not a continuum nuclear momentum integral. Functions are unchecked
source dependencies, with no derivative/domain qualification by construction.
"""
from typing import NamedTuple
import jax.numpy as jnp
from . import bosted_christy as response

NUCLEAR_SCALARS=('AM','MD')
NUCLEAR_VECTORS={'MEC':6,'MEC2009':8,'Afit':13,'EMCalpha':9,'EMCc':3}


class SmearingTables(NamedTuple):
    nuclear_weights: object
    nuclear_offsets: object
    deuterium_weights20: object
    deuterium_pz20: object
    deuterium_p2_20: object
    deuterium_weights200: object
    deuterium_p2_200: object


class SmearD(NamedTuple):
    f1: object
    ratio: object
    sigma_t: object
    sigma_l: object


class SmearA(NamedTuple):
    f1p: object
    f1d: object
    sigma_t: object
    sigma_l: object


def selected_map(parameters,prefix,a,*,positive_clip):
    """Literal lexical first-A insertion and lower_bound(A), else final key.

    A and schema are static selectors. Values remain live XML inputs. Empty
    maps are rejected rather than reconstructing an uninitialized native value.
    """
    if type(a) is not int or a<1:raise ValueError('Static positive mass number required')
    by_a={}
    for key in sorted(parameters):
        if key.startswith(prefix):
            pdg=int(key[len(prefix):])
            if pdg<0:raise ValueError('Negative ion keys are outside the declared Bosted A-map schema')
            mass_number=(pdg//10)%1000
            if pdg!=0 and mass_number!=0:by_a.setdefault(mass_number,key)
    if not by_a:raise ValueError('Explicit nonempty native XML A-map required')
    candidates=sorted(by_a);selected=next((x for x in candidates if a<=x),candidates[-1]);value=jnp.asarray(parameters[by_a[selected]])
    return jnp.maximum(value,0.) if positive_clip else value


def _transverse(parameters,q,w,c,deuterium=False):
    return response.sigma_resonance(parameters,q,w,constants=c,is_deuterium=deuterium)+response.sigma_nonresonance(parameters,q,w,constants=c,is_deuterium=deuterium)


def _longitudinal(parameters,q,w,c):
    return response.sigma_resonance(parameters,q,w,constants=c,polarization=1)+response.sigma_nonresonance(parameters,q,w,constants=c,polarization=1)


def smear_a(parameters,q2,w,fermi_width,separation_energy,*,constants,tables,alpha):
    """Native99-node FermiSmearingA; fermi_width is pF=0.5*kF, not kF."""
    q,w=jnp.broadcast_arrays(jnp.asarray(q2),jnp.asarray(w));p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);mn=p('PM');mp=p('MP')
    nu=(w*w-mn*mn+q)/(2*mn);qv=jnp.sqrt(nu*nu+q)
    shifted=w[...,None]**2+jnp.asarray(tables.nuclear_offsets)*jnp.asarray(fermi_width)[...,None]*2*qv[...,None]-jnp.asarray(separation_energy)[...,None]*2*(nu+mn)[...,None]
    present=shifted>1.159;wp=jnp.sqrt(jnp.where(present,shifted,1.232**2));qq=q[...,None]
    st=jnp.where(present,_transverse(parameters,qq,wp,constants),0.)
    sl=jnp.where(present,_longitudinal(parameters,qq,wp,constants),0.)
    sd=jnp.where(present,_transverse(parameters,qq,wp,constants,True),0.)
    weight=jnp.asarray(tables.nuclear_weights)/100.;f1scale=(shifted-mp*mp)/(8*jnp.pi*jnp.pi*alpha)
    return SmearA(*(jnp.sum(v*weight,axis=-1) for v in (st*f1scale,sd*f1scale,st,sl)))


def smear_d(parameters,q2,w,*,constants,tables,alpha,is_deuterium=False,use_mec=False):
    """Literal W²>1.30 20-bin switch, otherwise200 bins; no smoothing."""
    if type(is_deuterium) is not bool or type(use_mec) is not bool:raise TypeError('Static native booleans required')
    q,w=jnp.broadcast_arrays(jnp.asarray(q2),jnp.asarray(w));p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);mn=p('AM');md=p('MD');mp=p('MP')
    nu=(w*w-mn*mn+q)/(2*mn);qv=jnp.sqrt(nu*nu+q)
    def rule(weights,pz,p2,normalization):
        shifted=(md+nu[...,None]-jnp.sqrt(mn*mn+jnp.asarray(p2)))**2-qv[...,None]**2+2*qv[...,None]*jnp.asarray(pz)-jnp.asarray(p2)
        present=shifted>1.155;wp=jnp.sqrt(jnp.where(present,shifted,1.232**2));qq=q[...,None]
        st=jnp.where(present,_transverse(parameters,qq,wp,constants,is_deuterium),0.);weight=jnp.asarray(weights)/normalization
        f1=jnp.sum(st*(shifted-mp*mp)/(8*jnp.pi*jnp.pi*alpha)*weight,axis=-1)
        if is_deuterium:return f1,jnp.zeros_like(f1),jnp.zeros_like(f1)
        sl=jnp.where(present,_longitudinal(parameters,qq,wp,constants),0.)
        return f1,jnp.sum(st*weight,axis=-1),jnp.sum(sl*weight,axis=-1)
    coarse=rule(tables.deuterium_weights20,tables.deuterium_pz20,tables.deuterium_p2_20,10.)
    fine=rule(tables.deuterium_weights200,-1.+.01*(jnp.arange(200)+.5),tables.deuterium_p2_200,100.)
    f1,st,sl=(jnp.where(w*w>1.30,a,b) for a,b in zip(coarse,fine))
    if is_deuterium and use_mec:
        c=p('MEC');f1 += c[0]*jnp.exp(-(w-c[1])**2/c[2])/(1+jnp.maximum(.3,q)/c[3])**c[4]*nu**c[5]
    ratio=jnp.where(st!=0,sl/jnp.where(st!=0,st,1.),0.)
    return SmearD(f1,ratio,st,sl)


def mec2009(parameters,a,q2,w):
    """Native A>2 contribution, including its literal F1<=1e-9 zero cut."""
    if type(a) is not int or a<1:raise ValueError('Static positive A required')
    q,w=jnp.broadcast_arrays(jnp.asarray(q2),jnp.asarray(w))
    if a<=2:return jnp.zeros_like(q+w)
    p=lambda k:jnp.asarray(parameters[response.PREFIX+k]);mass=p('AM');c=p('MEC2009');nu=(w*w-mass*mass+q)/(2*mass);x=q/(2*mass*nu)
    p18=selected_map(parameters,'BostedChristy-p18@Pdg=',a,positive_clip=False)
    result=c[0]*jnp.exp(-(w-c[1])**2/c[2])/(1+jnp.maximum(.3,q)/c[3])**c[4]*nu**c[5]*(1+p18*a**(c[6]+c[7]*x))
    return jnp.where((w*w<=0)|(result<=1e-9),0.,result)


def emc(parameters,x,a):
    """Native x clamp [.0085,.70] and exponential/log-polynomial A factor."""
    if type(a) is not int or a<1:raise ValueError('Static positive A required')
    x=jnp.asarray(x)
    if a<=2:return jnp.ones_like(x)
    xx=jnp.clip(x,.0085,.70);c=jnp.asarray(parameters[response.PREFIX+'EMCc']);coefficient=jnp.asarray(parameters[response.PREFIX+'EMCalpha'])
    logx=jnp.log(xx);lnc=sum(c[i]*logx**i for i in range(3));power=sum(coefficient[i]*xx**i for i in range(9))
    return jnp.exp(lnc)*a**power
