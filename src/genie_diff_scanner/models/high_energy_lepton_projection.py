"""Developing n2 projection of the GLRES/HENuEl radiative density.

The outgoing-energy and hadronic W cuts set live inner limits. The remaining
n1 coordinate is not integrated here; this is not a native stochastic total.
Input points at zero radiator exponent remain unsupported by the density.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import high_energy_born as born,high_energy_lepton as density
from .dis_integrals import _ordered_edges
from .high_energy_lepton import pion_proxy
from ..core.contracts import Prediction,Status


def _positive_power(value,exponent):
    """Avoid the inactive 0**z logarithmic tangent at a clipped support edge."""
    positive=value>0
    return jnp.where(positive,jnp.exp(exponent*jnp.log(jnp.where(positive,value,1.))),0.)


def inner_limits(parameters,channel,energy,n1,*,constants,electron_mass,
                 outgoing_mass,n2_bounds=(0.,1.)):
    """Radiator-space intersection of exact native outgoing-energy cuts.

    For t<0, Eout=A+Bv decreases with v=1-x=n2**(1/zeta), B=t/(2me).
    All masses/constants are explicit; no normalization or boundary is detached.
    This low-level geometry requires the regular positive-zeta branch.
    """
    mi=electron_mass;mo=outgoing_mass;s=born.s_invariant(mi,energy)
    t=born.t_invariant(mi,mo,s,n1)
    zeta=jnp.real(born.couplings(constants).alpha)/jnp.pi*(jnp.log(-t/(mi*mi))-1.)
    lower,upper=born.phase_bounds(mi,mo,energy)
    a=(mi*mi-t)/(2*mi);b=t/(2*mi)
    vlo=jnp.clip((energy*upper-a)/b,0.,1.)
    vhi=jnp.clip((energy*lower-a)/b,0.,1.)
    if pion_proxy(channel):
        vhi=jnp.minimum(vhi,jnp.clip(1.-parameters['Xsec-Wmin']**2/s,0.,1.))
    lo=jnp.maximum(n2_bounds[0],_positive_power(vlo,zeta))
    hi=jnp.minimum(n2_bounds[1],_positive_power(vhi,zeta))
    hi=jnp.maximum(lo,jnp.where(lower<=upper,hi,lo))
    return lo,hi,zeta,s


def prediction(parameters,channel,energy,n1,*,constants,electron_mass,
               outgoing_mass,target,assume_free_electron=False,
               n2_bounds=(0.,1.),order=32):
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
          assume_free_electron=assume_free_electron)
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
        edges=_ordered_edges(cuts);width=edges[1:]-edges[:-1]
        nodes=edges[:-1,None]+width[:,None]*z
        active=width[:,None]>0
        # Empty panels use a regular interior n2, never an unsupported endpoint.
        result=density.prediction(parameters,channel,energy,n1,jnp.where(active,nodes,.5),
            constants=constants,electron_mass=electron_mass,outgoing_mass=outgoing_mass,
            target=target,assume_free_electron=assume_free_electron)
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
