"""Exact overflow-safe evaluation of the recorded PhotonCOHPXSec density.

The accepted ordinary density stays unchanged. Only Woods-Saxon hyperbolic
functions are algebraically rewritten for positive q; there is no small-q
extension, smoothing, truncation, altered support, or fitted normalization.
"""
import jax
import jax.numpy as jnp
from . import high_energy_born as born, photon_born
from .photon_coherent import Constants, chart, discriminant
from ..core.contracts import Prediction, Status, Target


def woods_saxon_squared(q, radius, diffuseness):
    """Native analytic expression using exact exp-based hyperbolic identities.

    For x=pi*a*q>0: csch(x)=2 exp(-x)/(1-exp(-2x)) and
    coth(x)=(1+exp(-2x))/(1-exp(-2x)). q=0 stays undefined.
    """
    q,r,a=map(jnp.asarray,(q,radius,diffuseness))
    pa=jnp.pi*a;x=pa*q;den=-jnp.expm1(-2*x)
    csch=2*jnp.exp(-x)/den
    coth=(1+jnp.exp(-2*x))/den
    form=3*pa/(r*r+pa*pa)/(q*r)*csch
    form *= pa*coth*jnp.sin(q*r)-r*jnp.cos(q*r)
    return form*form


def prediction(parameters, energy, n1, n2, n3, *, target, probe_pdg,
               constants, assume_free_nucleon=False):
    """Raw per-nucleus d³σ/dn1 dn2 dn3 in GeV⁻²; derivatives unqualified.

    The currently represented process domain is six signed neutrino flavors,
    no hit nucleon and an explicit ion target. Native charged-lepton process
    acceptance is not silently extended into a validated flavor profile.
    """
    if parameters != {}:
        raise ValueError('PhotonCOHPXSec has no owning continuous XML controls')
    if not isinstance(target,Target) or target.kind != 'nucleus':
        raise ValueError('Explicit ion target without a hit nucleon required')
    if probe_pdg not in (-16,-14,-12,12,14,16):
        raise NotImplementedError('Only the six signed neutrino flavor mappings are represented')
    if type(assume_free_nucleon) is not bool:
        raise ValueError('Explicit native free-nucleon bit required')
    # Native's free-nucleon early return occurs after the identical coherent
    # nuclear result and applies no alternative scaling.
    c = constants
    inputs = jnp.asarray(tuple(c.born)+tuple(c[1:])+(energy,n1,n2,n3))
    numeric_constants = jnp.asarray(tuple(c.born)+tuple(c[1:]))
    valid = (jnp.all(jnp.isfinite(inputs)) & jnp.all(numeric_constants>0)
             & (energy>0) & (n1>=-1) & (n1<=1) & (n2>=0) & (n2<=1)
             & (n3>=0) & (n3<=1))
    ml = {12:c.electron_mass,14:c.muon_mass,16:c.tau_mass}[abs(probe_pdg)]
    mass = target.Z*c.proton_mass+(target.A-target.Z)*c.neutron_mass

    def result(value,status,gradient):
        return Prediction(jnp.asarray(value)[None],jnp.asarray(status)[None],
                          jnp.asarray(gradient)[None],jnp.full((1,),jnp.nan))

    def physical(_):
        delta = discriminant(energy,mass,ml+c.born.mass_w)
        def active(_):
            geometry = chart(energy,n1,n2,n3,target_mass=mass,lepton_mass=ml,mass_w=c.born.mass_w)
            s12,s13,q2,s,lam,log_s,log_q,low,high,qlow,qhigh = geometry
            defined = (jnp.all(jnp.isfinite(geometry)) & (s12>0) & (q2>0)
                       & (s>0) & (lam>=0) & (low>0) & (high>low)
                       & (qlow>0) & (qhigh>qlow))
            def density(_):
                mt = photon_born.transverse(s12,s13,q2,ml*ml,constants=c.born)
                mt *= 1-s12/2/energy/mass-(s12/2/energy)**2/q2
                longitudinal = photon_born.longitudinal(s12,s13,q2,ml*ml,constants=c.born)
                longitudinal *= (1-s12/4/energy/mass)**2
                phase = 1/32/jnp.pi**2/s12*jnp.sqrt(lam)*log_q*log_s
                factor = jnp.real(born.couplings(c.born).alpha)*target.Z**2
                factor *= woods_saxon_squared(jnp.sqrt(q2),1.126*c.fermi_unit*target.A**(1/3),.523*c.fermi_unit)
                value = (mt+longitudinal)*phase*factor
                status = jnp.where(jnp.isfinite(value)&(value>=0),
                                   jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),Status.UNQUALIFIED)
                edge = (n1==-1)|(n1==1)|(n2==0)|(n2==1)|(n3==0)|(n3==1)|(delta==0)
                gradient = jnp.where(edge,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED)
                return result(value,status,gradient)
            return jax.lax.cond(defined,density,lambda _:result(jnp.nan,Status.UNQUALIFIED,Status.UNQUALIFIED),None)
        return jax.lax.cond(delta<0,lambda _:result(0.,Status.PHYSICAL_ZERO,Status.PHYSICAL_ZERO),active,None)
    return jax.lax.cond(valid,physical,lambda _:result(jnp.nan,Status.INVALID_INPUT,Status.INVALID_INPUT),None)
