"""Developing stationary-nucleus AR Interaction wrapper and angular measure.

The direct current remains separately qualified. This wrapper adds native
rectangular x/y support and threshold, with convention masses kept distinct
from the direct model's PDG/fm masses. No total or projection certificate.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import coherent_ar


class Constants(NamedTuple):
    nucleon_mass: object
    pion_mass: object
    neutral_pion_mass: object
    epsilon: object
    cm2: object


class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object
    x: object
    y: object
    q2: object


def kinematics(energy,lepton_energy,theta_lepton,*,lepton_mass,constants):
    """Native GSL wrapper state, using the physical final-lepton four-vector."""
    e,el,theta=map(jnp.asarray,(energy,lepton_energy,theta_lepton))
    momentum=jnp.sqrt(jnp.where(el>lepton_mass,el*el-lepton_mass*lepton_mass,1.))
    momentum=jnp.where(el>lepton_mass,momentum,0.)
    # Explicit four-vector invariant preserves the source coordinate convention.
    q2=(momentum*jnp.sin(theta))**2+(e-momentum*jnp.cos(theta))**2-(e-el)**2
    nu=e-el
    x=q2/(2*jnp.where(nu!=0,nu,1.)*constants.nucleon_mass)
    y=nu/jnp.where(e>0,e,1.)
    return x,y,q2


def support(energy,lepton_energy,theta_lepton,*,target_mass,lepton_mass,
            current,constants):
    if current not in ('CC','NC'):raise ValueError('Explicit CC or NC required')
    x,y,q2=kinematics(energy,lepton_energy,theta_lepton,lepton_mass=lepton_mass,constants=constants)
    c=constants;e=jnp.asarray(energy);safe_e=jnp.where(e>0,e,1.)
    produced=c.pion_mass if current=='CC' else c.neutral_pion_mass
    mass=lepton_mass+produced
    threshold=mass+mass*mass/(2*target_mass)
    ylo=c.pion_mass/safe_e+c.epsilon;yhi=1-lepton_mass/safe_e-c.epsilon
    accepted=(e>threshold)&(x>=c.epsilon)&(x<=1-c.epsilon)&(y>=ylo)&(y<=yhi)
    return accepted,x,y,q2


def density(energy,lepton_energy,theta_lepton,theta_pion,relative_phi,*,
            target_mass,lepton_mass,wrapper_constants,measure='fivefold',**direct_options):
    """GeV^-3 wrapper density, or its explicit polar-angle integrand.

    ``fivefold`` is per dEl dOmega_l dOmega_pi. ``polar_integrand`` integrates
    the common azimuth analytically and supplies 2*pi*sin(theta_l)*sin(theta_pi)
    for dEl dtheta_l dtheta_pi d(relative_phi). This is not a finite bin.
    Pass direct_lepton_mass in fm^-1 separately from the wrapper's PDG mass.
    """
    if measure not in ('fivefold','polar_integrand'):raise ValueError('Explicit AR measure required')
    options=dict(direct_options)
    options['lepton_mass']=options.pop('direct_lepton_mass')
    c=wrapper_constants
    valid=(jnp.all(jnp.isfinite(jnp.asarray(c)))&jnp.all(jnp.asarray(c)>0)
           &(c.epsilon<.5)&jnp.isfinite(target_mass)&(target_mass>0)
           &jnp.isfinite(lepton_mass)&(lepton_mass>=0))
    accepted,x,y,q2=support(energy,lepton_energy,theta_lepton,target_mass=target_mass,
                            lepton_mass=lepton_mass,current=options['current'],constants=c)
    result=coherent_ar.density(energy,lepton_energy,theta_lepton,theta_pion,relative_phi,**options)
    value=result.value*(1e-38*c.cm2)
    if measure=='polar_integrand':value*=2*jnp.pi*jnp.sin(theta_lepton)*jnp.sin(theta_pion)
    invalid=(~valid)|(result.value_status==Status.INVALID_INPUT)
    status=jnp.where(invalid,Status.INVALID_INPUT,
                      jnp.where(accepted,result.value_status,Status.PHYSICAL_ZERO))
    value=jnp.where(invalid,jnp.nan,jnp.where(accepted,value,0.))
    return Result(value,status,jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status),x,y,q2)
