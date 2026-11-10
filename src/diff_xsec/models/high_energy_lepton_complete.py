"""Literal GLRES/HENuEl point endpoints with explicit source statuses."""
import jax.numpy as jnp
from jax.scipy.special import gammaln, gammasgn

from . import high_energy_born as born, he_native_arithmetic as native
from .high_energy_lepton import EULER_GAMMA,pion_proxy
from ..core.contracts import Prediction, Status



def radiator(energy,n1,*,constants,electron_mass,outgoing_mass):
    """Owning point s, t and radiator exponent in the native operation order."""
    mi,mo=electron_mass,outgoing_mass
    s=native.s_invariant(mi,energy)
    t=native.t_invariant(mi,mo,s,n1)
    alpha=jnp.real(born.couplings(constants).alpha)
    zeta=alpha/jnp.pi*(2*jnp.log(jnp.sqrt(-t)/mi)-1.)
    return s,t,zeta


def point(parameters,channel,energy,n1,n2,*,constants,electron_mass,outgoing_mass,count):
    """Ordinary native chart, retaining isolated literal endpoint behavior."""
    e,c,n=map(jnp.asarray,(energy,n1,n2))
    mi,mo=electron_mass,outgoing_mass
    p=parameters
    valid=(jnp.all(jnp.isfinite(jnp.asarray((e,c,n)+tuple(p.values()))))&
           (e>0)&(c>=-1)&(c<=1)&(n>=0)&(n<=1))
    s,t,zeta=radiator(e,c,constants=constants,electron_mass=mi,outgoing_mass=mo)
    omx=n**(1/zeta)
    sr=s*(1-omx)
    tr=t*(1-omx)
    lower,upper=native.phase_bounds(mi,mo,e)
    fraction=native.outgoing_energy_fraction(mi,t,omx,e)
    known_zero=(t>0)|(omx<0)|(omx>1)|(fraction<lower)|(fraction>upper)
    pion=pion_proxy(channel)
    if pion:
        known_zero |= jnp.sqrt(sr)<p['Xsec-Wmin']
    prefactor=gammasgn(1+zeta)*jnp.exp(zeta*(.75-EULER_GAMMA)-gammaln(1+zeta))
    # In this exact native t=0 limit, omx is one and TMath Gamma leaves
    # the exponential contribution at zero. Keep the signed isolated value.
    prefactor=jnp.where(jnp.isneginf(zeta),0.,prefactor)
    soft=prefactor+omx*(omx-2)/2/n
    if channel.model=='GLRES':
        index=2 if channel.outgoing_pdg==11 else 0
    elif channel.probe==12:
        index=3
    elif channel.current=='CC':
        index=1
    else:
        index=4 if channel.probe>0 else 5
    matrix=born.matrix_elements(sr,tr,mi,mo,constants=constants)[...,index]
    value=jnp.pi/4/(s-mi*mi)*soft*jnp.maximum(matrix,0.)*count*(64.41/10.63 if pion else 1.)
    value=jnp.where(known_zero,0.,value)
    status=jnp.where(~valid,Status.INVALID_INPUT,
             jnp.where(~jnp.isfinite(value),
               jnp.where((n==0)|(t==0)|(zeta==0),Status.UNQUALIFIED,Status.NONCONVERGED),
             jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],gradient[None],jnp.full((1,),jnp.nan))
