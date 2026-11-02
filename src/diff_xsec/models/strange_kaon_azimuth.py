"""Exact ordinary-chart azimuth reduction of the literal single-kaon matrix.

A separately recorded AST proof establishes degree <=2 in cos(phi_kq), with
phi-independent denominators, for all three native matrix expressions. Three
uniform periodic nodes therefore integrate the complete polynomial exactly.
This statement requires finite coefficients and nonzero propagator divisors;
child status and the original support/singular exclusions remain explicit.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import strange_kaon as density
from .strange_kaon_projection import support
from ..core.contracts import Prediction,Status


def azimuth(parameters,energy,lepton_kinetic,kaon_kinetic,costheta,*,reaction,target,
            probe_pdg,hit_mass,lepton_mass,constants):
    """Integral over dphi in [0,2π], GeV⁻⁴ per nucleus per dTl dTk dcosθ."""
    phi=jnp.asarray((0.,2*jnp.pi/3,4*jnp.pi/3))
    def evaluate(angle):
        r=density.prediction(parameters,energy,lepton_kinetic,kaon_kinetic,costheta,angle,reaction=reaction,target=target,probe_pdg=probe_pdg,hit_mass=hit_mass,lepton_mass=lepton_mass,constants=constants)
        return r.values[0],r.value_status[0],r.gradient_status[0]
    values,statuses,gradients=jax.lax.map(evaluate,phi);value=(2*jnp.pi/3)*jnp.sum(values);status=jnp.max(statuses)
    status=jnp.where(jnp.any(statuses==Status.INVALID_INPUT),Status.INVALID_INPUT,status)
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    gradient=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(jnp.any(gradients==Status.UNDEFINED_DERIVATIVE),Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],gradient[None],jnp.asarray([jnp.nan]))


def outgoing(parameters,energy,lepton_kinetic,costheta,*,reaction,target,probe_pdg,
             hit_mass,lepton_mass,constants,kaon_order=128):
    """Live-support Tk integral of exact azimuth, GeV⁻³ per nucleus."""
    if type(kaon_order)is not int or kaon_order<2:raise ValueError('Static kaon quadrature order >=2 required')
    if set(parameters)!=set(density.KEYS):raise ValueError('All six owning XML controls required')
    b=support(energy,lepton_kinetic,costheta,reaction=reaction,hit_mass=hit_mass,lepton_mass=lepton_mass,constants=constants)
    pvalid=jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values()))))&(parameters['PionDecayConstant']>0)
    z,w=np.polynomial.legendre.leggauss(kaon_order);tk=b.lower+(b.upper-b.lower)*jnp.asarray((z+1)/2);weights=jnp.where(b.valid&pvalid&b.nonempty&b.supported,(b.upper-b.lower)*jnp.asarray(w/2),0.)
    def evaluate(t):
        r=azimuth(parameters,energy,lepton_kinetic,t,costheta,reaction=reaction,target=target,probe_pdg=probe_pdg,hit_mass=hit_mass,lepton_mass=lepton_mass,constants=constants)
        return r.values[0],r.value_status[0]
    values,statuses=jax.lax.map(jax.checkpoint(evaluate),tk,batch_size=8);active=weights!=0;value=jnp.sum(jnp.where(active,values*weights,0.));status=jnp.max(jnp.where(active,statuses,Status.OK))
    status=jnp.where(jnp.any(active&(statuses==Status.INVALID_INPUT)),Status.INVALID_INPUT,status)
    status=jnp.where(~b.supported,Status.UNSUPPORTED,status);status=jnp.where(~b.valid|~pvalid,Status.INVALID_INPUT,status)
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
