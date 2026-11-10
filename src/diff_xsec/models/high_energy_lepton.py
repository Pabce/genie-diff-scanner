"""Developing GLRES/HENuEl density on the native open radiative square.

Measure: dn1 dn2 in GeV^-2 per target electron count. The endpoints and zero
radiator exponent remain explicitly unsupported in this initial raw profile.
No total, external-energy projection or gradient certificate is supplied.
"""
from typing import NamedTuple
import jax.numpy as jnp
from jax.scipy.special import gammaln
from . import high_energy_born as born
from ..core.contracts import Prediction,Status,Target

EULER_GAMMA=.5772156649015328606


class Channel(NamedTuple):
    model:str
    probe:int
    current:str
    outgoing_pdg:int


def channels():
    """The native HELeptonInteractionListGenerator's eleven electron channels."""
    return (tuple(Channel('GLRES',-12,'CC',p) for p in (11,13,15,211))
          +tuple(Channel('HENuEl',p,'CC',p-1) for p in (12,14,16))
          +tuple(Channel('HENuEl',p,'NC',11) for p in (14,16,-14,-16)))



def valid_direct_channel(channel):
    """Exact GLRES/HENuEl owning process predicates after typed no-hit binding."""
    if (not isinstance(channel,Channel) or type(channel.probe) is not int or channel.probe==0 or
            type(channel.outgoing_pdg) is not int or channel.outgoing_pdg==0):
        return False
    if channel.model=='GLRES':
        return channel.probe==-12 and channel.current=='CC'
    if channel.model!='HENuEl' or channel.probe==-12:
        return False
    if channel.probe==12:
        return channel.current=='CC'
    return not (channel.probe in (-14,-16) and channel.current=='CC')


def pion_proxy(channel):
    return channel.model=='GLRES' and channel.outgoing_pdg in (111,211,-211)

def prediction(parameters,channel,energy,n1,n2,*,constants,electron_mass,
               outgoing_mass,target,assume_free_electron=False):
    if channel not in channels():raise NotImplementedError('Explicit native generated electron channel required')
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
    es=jnp.where(valid,e,1e6);cs=jnp.where(valid,c,0.);ns=jnp.where(valid&(n>0)&(n<1),n,.5)
    mis=jnp.where(jnp.isfinite(mi)&(mi>0),mi,.000511);mos=jnp.where(jnp.isfinite(mo)&(mo>=0),mo,.1)
    s=born.s_invariant(mis,es);t=born.t_invariant(mis,mos,s,cs)
    alpha=jnp.real(born.couplings(constants).alpha)
    zeta=alpha/jnp.pi*(2.*jnp.log(jnp.sqrt(jnp.where(t<0,-t,1.))/mis)-1.)
    regular=(t<0)&(zeta>0)&jnp.isfinite(zeta)&(n>0)&(n<1)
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
    if channel.outgoing_pdg==211:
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
