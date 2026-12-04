"""Support-partitioned GLRES/HENuEl radiative integrals under qualification.

The separate first projection retained the native max(0,ME) inside unsplit
quadrature. This continuation adds exact CCV amplitude-zero panel boundaries.
It preserves that source and all failed refinement artifacts unchanged.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import high_energy_born as born,high_energy_lepton_endpoint as density
from .high_energy_lepton_projection import inner_limits,_positive_power
from .dis_integrals import _ordered_edges
from ..core.contracts import Prediction,Status


def exchange_scales(channel,constants,electron_mass,outgoing_mass):
    """Spacelike propagator scales for ordinary t/u numerical partitions."""
    k=jnp.asarray([.016,.064,.25,1.,4.,16.,64.])
    t_scales=k*constants.mass_w**2 if channel.model=='HENuEl' and channel.current=='CC' else jnp.empty((0,))
    uses_u=(channel.model=='GLRES' and channel.outgoing_pdg==11) or (
        channel.model=='HENuEl' and (channel.probe==12 or channel.current=='NC'))
    z_scale=constants.mass_z**2-electron_mass**2-outgoing_mass**2
    u_scales=k*z_scale if uses_u else jnp.empty((0,))
    return t_scales,u_scales


def n2_prediction(parameters,channel,energy,n1,*,constants,electron_mass,
               outgoing_mass,target,assume_free_electron=False,
               n2_bounds=(0.,1.),order=32,resolve_exchange=False,allow_direct=False):
    """GeV^-2 per unit n1, raw quadrature with unknown numerical error.

    Signed native amplitudes are clipped only by the owning density. Static
    panels around the live complex-W pole improve ordinary quadrature, with
    every panel boundary differentiated. Refinement is the caller's obligation.
    """
    if type(order) is not int or order<2:raise ValueError('Static Gauss order>=2 required')
    if jnp.ndim(energy)!=0 or jnp.ndim(n1)!=0:raise ValueError('Scalar energy/n1 required; use vmap for batches')
    if jnp.asarray(n2_bounds).shape!=(2,):raise ValueError('Two n2 bounds required')
    probe=density.prediction(parameters,channel,energy,n1,.5,constants=constants,
          electron_mass=electron_mass,outgoing_mass=outgoing_mass,target=target,
          assume_free_electron=assume_free_electron,allow_direct=allow_direct)
    bounds=jnp.asarray(n2_bounds);valid=jnp.all(jnp.isfinite(bounds))&(bounds[0]>=0)&(bounds[1]<=1)&(bounds[1]>=bounds[0])
    s=born.s_invariant(electron_mass,energy);t=born.t_invariant(electron_mass,outgoing_mass,s,n1)
    zeta=jnp.real(born.couplings(constants).alpha)/jnp.pi*(jnp.log(jnp.where(t<0,-t,1.)/(electron_mass*electron_mass))-1.)
    regular=(t<0)&(zeta>0)
    z,w=np.polynomial.legendre.leggauss(order);z=jnp.asarray((z+1)/2);w=jnp.asarray(w/2)
    def compute(_):
        lo,hi,zeta,s=inner_limits(parameters,channel,energy,n1,constants=constants,
                electron_mass=electron_mass,outgoing_mass=outgoing_mass,n2_bounds=bounds)
        cuts=jnp.asarray([lo,hi])
        if channel.model=='GLRES':
            offsets=jnp.asarray([-64.,-16.,-4.,-1.,0.,1.,4.,16.,64.])
            sr=constants.mass_w**2+offsets*constants.mass_w*constants.width_w
            pole_cuts=_positive_power(jnp.clip(1.-sr/s,0.,1.),zeta)
            cuts=jnp.concatenate((cuts,jnp.clip(pole_cuts,lo,hi)))
        if channel.model=='HENuEl' and channel.current=='CC' and channel.probe!=12:
            # PXSecCCV numerator is (s_r-mo²)(s_r-me²). Native max(0,ME)
            # changes branch at both roots; all other factors are nonnegative.
            # Integrate both surviving intervals without smoothing or freezing.
            roots=jnp.asarray([outgoing_mass**2,electron_mass**2])
            amplitude_cuts=_positive_power(jnp.clip(1.-roots/s,0.,1.),zeta)
            cuts=jnp.concatenate((cuts,jnp.clip(amplitude_cuts,lo,hi)))
        if resolve_exchange:
            t_scale,u_scale=exchange_scales(channel,constants,electron_mass,outgoing_mass)
            transfer=-t
            complement=s-transfer
            loss=jnp.concatenate((t_scale/transfer,u_scale/jnp.where(complement>0,complement,1.)))
            locations=_positive_power(jnp.clip(1-loss,0.,1.),zeta)
            cuts=jnp.concatenate((cuts,jnp.clip(locations,lo,hi)))
        edges=_ordered_edges(cuts);width=edges[1:]-edges[:-1]
        nodes=edges[:-1,None]+width[:,None]*z
        active=width[:,None]>0
        # Empty panels use a regular interior n2, never an unsupported endpoint.
        result=density.prediction(parameters,channel,energy,n1,jnp.where(active,nodes,.5),
            constants=constants,electron_mass=electron_mass,outgoing_mass=outgoing_mass,
            target=target,assume_free_electron=assume_free_electron,allow_direct=allow_direct)
        status=jnp.max(jnp.where(active,result.value_status[0],Status.OK))
        status=jnp.where(jnp.any(active&(result.value_status[0]==Status.INVALID_INPUT)),Status.INVALID_INPUT,status)
        value=jnp.sum(jnp.where(active,width[:,None]*w*jnp.where(jnp.isfinite(result.values[0]),result.values[0],0.),0.))
        status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(value),Status.UNQUALIFIED,status)
        return value,status
    value,status=jax.lax.cond(valid&(probe.value_status[0]<=Status.PHYSICAL_ZERO)&regular,
                  compute,lambda _:(jnp.asarray(0.),jnp.asarray(Status.OK,dtype=jnp.int64)),operand=None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(probe.value_status[0]>Status.PHYSICAL_ZERO,probe.value_status[0],status))
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),status)
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan)[None],status[None],
        jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status)[None],jnp.asarray([jnp.nan]))
