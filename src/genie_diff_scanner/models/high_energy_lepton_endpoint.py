"""Positive-radiator upper-endpoint continuation for radiative integration.

At n2=1 and zeta>0, the native density is finite. Extremely narrow exact
CCV support panels can round interior Gauss nodes to this endpoint. This
continuation evaluates the original expression there; it does not clamp or
shift quadrature nodes. n2=0 and nonpositive-zeta endpoints stay unsupported.
The established open-square module remains unchanged.
"""
import jax.numpy as jnp
from jax.scipy.special import gammaln
from . import high_energy_born as born
from .high_energy_lepton import channels,pion_proxy,valid_direct_channel,EULER_GAMMA
from ..core.contracts import Prediction,Status,Target


def prediction(parameters,channel,energy,n1,n2,*,constants,electron_mass,
               outgoing_mass,target,assume_free_electron=False,allow_direct=False):
    if channel not in channels() and not (allow_direct and valid_direct_channel(channel)):
        raise NotImplementedError('Explicit native electron channel required')
    keys={'Xsec-Wmin'} if channel.model=='GLRES' else set()
    if set(parameters)!=keys:raise ValueError('Exact active continuous XML closure required')
    if not isinstance(target,Target):raise TypeError('Explicit target required')
    if not isinstance(assume_free_electron,bool):raise ValueError('Assume-free-electron bit is discrete')
    e,c,n=map(jnp.asarray,(energy,n1,n2));mi=jnp.asarray(electron_mass);mo=jnp.asarray(outgoing_mass)
    native_constants=jnp.asarray(tuple(constants))
    valid=(jnp.all(jnp.isfinite(native_constants))&jnp.all(native_constants>0)
           &jnp.isfinite(mi)&(mi>0)&jnp.isfinite(mo)&(mo>=0)
           &jnp.isfinite(e)&(e>0)&jnp.isfinite(c)&(c>=-1)&(c<=1)
           &jnp.isfinite(n)&(n>=0)&(n<=1))
    if keys:valid &= jnp.isfinite(parameters['Xsec-Wmin'])&(parameters['Xsec-Wmin']>=0)
    es=jnp.where(valid,e,1e6);cs=jnp.where(valid,c,0.);ns=jnp.where(valid&(n>0)&(n<=1),n,.5)
    mis=jnp.where(jnp.isfinite(mi)&(mi>0),mi,.000511);mos=jnp.where(jnp.isfinite(mo)&(mo>=0),mo,.1)
    s=born.s_invariant(mis,es);t=born.t_invariant(mis,mos,s,cs)
    alpha=jnp.real(born.couplings(constants).alpha)
    zeta=alpha/jnp.pi*(2.*jnp.log(jnp.sqrt(jnp.where(t<0,-t,1.))/mis)-1.)
    regular=(t<0)&(zeta>0)&jnp.isfinite(zeta)&(n>0)&(n<=1)
    zs=jnp.where(regular,zeta,.1)
    omx=ns**(1./zs)
    pdf_soft=jnp.exp(zs*(.75-EULER_GAMMA)-gammaln(1.+zs))+omx*(omx-2.)/2./ns
    sr=s*(1.-omx);tr=t*(1.-omx);eout=(mis*mis-tr)/2./mis
    supported=born.in_phase_space(mis,mos,es,eout)
    amplitudes=born.matrix_elements(sr,tr,mis,mos,constants=constants)
    if channel.model=='GLRES':
        index=2 if channel.outgoing_pdg==11 else 0
    elif channel.probe==12:index=3
    elif channel.current=='CC':index=1
    else:index=4 if channel.probe>0 else 5
    value=jnp.pi/4./(s-mis*mis)*pdf_soft*jnp.maximum(0.,amplitudes[...,index])
    if pion_proxy(channel):
        supported &= jnp.sqrt(jnp.maximum(sr,0.))>=parameters['Xsec-Wmin']
        value*=64.41/10.63
    if not assume_free_electron:value*=target.Z
    # Native returns before the radiative expression for t>0, and rejects
    # omx>1 for negative zeta on the open n2 interval. Keep these physical zeros.
    native_zero=(t>0)|((t<0)&(zeta<0)&(n>0)&(n<1))
    value=jnp.where(native_zero|~supported,0.,value)
    regular_or_zero=regular|native_zero
    status=jnp.where(~valid,Status.INVALID_INPUT,
             jnp.where(~regular_or_zero,Status.UNSUPPORTED,
             jnp.where(jnp.isfinite(value),jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),Status.UNQUALIFIED)))
    gradient=jnp.where(status>Status.PHYSICAL_ZERO,status,Status.UNQUALIFIED)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None,...],status[None,...],gradient[None,...],jnp.full_like(value[None,...],jnp.nan))
