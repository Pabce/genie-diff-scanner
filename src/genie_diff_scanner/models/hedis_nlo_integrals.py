"""Developing finite W,Q² projection of the live HEDIS NLO channel graph.

Uses the reviewed LO interpolation-cell geometry, with the full NLO/LO
channel correction evaluated at every node. Only wholly supported rectangles
are accepted. This is not the owning native cached/stochastic total.
"""
import jax
import jax.numpy as jnp
from . import hedis_lo as he,hedis_lo_integrals as geometry,hedis_nlo_xsec as xs
from ..core.contracts import Prediction,Status


def from_tables(parameters,tables,channel_list,channel_index,energy,*,w_bounds,
                q2_bounds,order=12,constants=he.Constants(),**options):
    if set(parameters)!=set(xs.KEYS):raise ValueError('Complete HEDIS XML closure required')
    xs.lo_xsec._check_target(options['target'])
    if not channel_list or tuple(channel_list)!=he.channels(channel_list[0].current,channel_list[0].probe,channel_list[0].hit):raise ValueError('Complete ordered native channel list required')
    if type(channel_index) is not int or not 0<=channel_index<len(channel_list):raise ValueError('Static valid channel index required')
    channel=channel_list[channel_index];mass=constants.proton_mass if channel.hit==2212 else constants.neutron_mass
    phase_space=options.get('phase_space',xs.phase.Constants());lepton_mass=options['lepton_mass'];fermi_constant=options.get('fermi_constant',xs.lo_xsec.FERMI_CONSTANT)
    defined=tables.quark_lo.defined&tables.nucleon_lo.defined&tables.nucleon_nlo.defined
    construction=jnp.where(tables.value_status!=Status.OK,tables.value_status,jnp.where(defined,Status.OK,Status.INVALID_INPUT))
    edges,valid=geometry.panel_edges(parameters,tables.quark_lo,mass,w_bounds=w_bounds,q2_bounds=q2_bounds)
    valid &= (jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values()))))
              &jnp.isfinite(energy)&(energy>0)&jnp.isfinite(lepton_mass)&(lepton_mass>=0)
              &jnp.isfinite(mass)&(mass>0)&(parameters['MassW']>0)&(parameters['MassZ']>0)
              &jnp.isfinite(fermi_constant)&(fermi_constant>0)
              &jnp.all(jnp.isfinite(jnp.asarray(tuple(phase_space))))
              &((parameters['Rho']!=1) if channel.current=='NC' else True))
    contained=geometry.rectangle_supported(parameters,channel,energy,mass,lepton_mass,w_bounds=w_bounds,q2_bounds=q2_bounds,phase_space=phase_space)
    def compute(bounds):
        x,q,weight=geometry.panel_nodes(tables.quark_lo,mass,bounds,q2_bounds=q2_bounds,order=order)
        active=weight>0
        supported=xs.lo_xsec._supported(parameters,channel,energy,x,q,lepton_mass,constants,phase_space)
        result=xs.from_tables(parameters,tables,channel_list,channel_index,energy,x,q,constants=constants,**options)
        values=result.values[0];child=result.value_status[0]
        status=jnp.max(jnp.where(active,child,Status.OK))
        status=jnp.where(jnp.any(active&(child==Status.INVALID_INPUT)),Status.INVALID_INPUT,
               jnp.where(status>Status.PHYSICAL_ZERO,status,
               jnp.where(jnp.any(active&~supported),Status.UNSUPPORTED,
               jnp.where(jnp.any(active&~jnp.isfinite(values)),Status.UNQUALIFIED,status))))
        total=jnp.sum(jnp.where(active,weight*jnp.where(jnp.isfinite(values),values,0.),0.))
        gradient=jnp.max(jnp.where(active,result.gradient_status[0],tables.gradient_status))
        return total,status,gradient
    def one(bounds):
        return jax.lax.cond(bounds[1]>bounds[0],jax.checkpoint(compute),
            lambda _:(jnp.asarray(0.),jnp.asarray(Status.OK,dtype=jnp.int64),jnp.asarray(tables.gradient_status,dtype=jnp.int64)),bounds)
    values,statuses,gradients=jax.lax.map(one,jnp.stack((edges[:-1],edges[1:]),axis=1))
    total=jnp.sum(values);status=jnp.where(~valid|jnp.any(statuses==Status.INVALID_INPUT),Status.INVALID_INPUT,
        jnp.where(construction!=Status.OK,construction,jnp.where(~contained,Status.UNSUPPORTED,jnp.max(statuses))))
    status=jnp.where((status<=Status.PHYSICAL_ZERO)&~jnp.isfinite(total),Status.UNQUALIFIED,status)
    status=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(total==0,Status.PHYSICAL_ZERO,Status.OK),status)
    gradient=jnp.where(status>Status.PHYSICAL_ZERO,status,jnp.max(gradients))
    return Prediction(jnp.where(status<=Status.PHYSICAL_ZERO,total,jnp.nan)[None],status[None],gradient[None],jnp.asarray([jnp.nan]))


def integral(parameters,pdf,alpha,channel,topology,energy,*,nlo_constants,
             w_bounds,q2_bounds,order=12,coefficient_order=128,nx=8,nq2=4,
             threshold=1,serialization='continuous',nlo_profile,
             constants=he.Constants(),**options):
    """GeV^-2 channel rate; reconstruct all XML-dependent tables inside AD."""
    channels=he.channels(channel.current,channel.probe,channel.hit)
    if channel not in channels:raise ValueError('Invalid HEDIS channel')
    tables=xs.build_tables(parameters,pdf,alpha,channels,topology,nlo_constants=nlo_constants,
        nx=nx,nq2=nq2,threshold=threshold,serialization=serialization,nlo_profile=nlo_profile,
        order=coefficient_order,constants=constants)
    return from_tables(parameters,tables,channels,channels.index(channel),energy,
        w_bounds=w_bounds,q2_bounds=q2_bounds,order=order,constants=constants,**options)
