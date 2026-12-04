"""Developing live support chart for a deterministic ordinary-wrapper AR total.

This is geometry only. It neither evaluates the microscopic current nor
reproduces native COHXSecAR's stochastic split/default or defective unsplit
numerical procedure. Wrapper masses are GeV, direct masses are fm^-1 with an
explicit hbar conversion. Numerical/branch derivatives remain unqualified.
"""
from typing import NamedTuple
import jax.numpy as jnp
from ..core.contracts import Status


class EnergyBounds(NamedTuple):
    lower: object
    upper: object
    value_status: object
    gradient_status: object


class TransferBounds(NamedTuple):
    lower: object
    upper: object
    momentum: object
    value_status: object
    gradient_status: object


class Point(NamedTuple):
    lepton_energy: object
    cosine: object
    q2: object
    measure: object
    value_status: object
    gradient_status: object


def energy_bounds(energy, *, target_mass, lepton_mass, direct_lepton_mass,
                  direct_pion_mass, hbar, current, constants):
    """Intersect native YLim with the ordinary current's open intrinsic support.

    Interior quadrature nodes are required. The wrapper's charged-pion y cut
    remains distinct from its NC neutral-pion production threshold and the
    direct current's supplied pion mass.
    """
    if current not in ('CC','NC'):
        raise ValueError('Explicit CC or NC current required')
    e,m,ml,dml,dmp,hb=map(jnp.asarray,(energy,target_mass,lepton_mass,
                                    direct_lepton_mass,direct_pion_mass,hbar))
    c=constants
    values=jnp.asarray((e,m,ml,dml,dmp,hb,*c))
    valid=(jnp.all(jnp.isfinite(values))&(e>0)&(m>0)&(ml>=0)&(dml>=0)
           &(dmp>0)&(hb>0)&jnp.all(jnp.asarray(c)>0)&(c.epsilon<.5))
    if current=='NC':valid &= (ml==0)&(dml==0)
    produced=c.pion_mass if current=='CC' else c.neutral_pion_mass
    threshold=ml+produced+(ml+produced)**2/(2*jnp.where(m>0,m,1.))
    lower=jnp.maximum(ml+c.epsilon*e,hb*dml)
    upper=jnp.minimum((1-c.epsilon)*e-c.pion_mass,e-hb*dmp)
    active=(e>threshold)&(e>hb*(dml+dmp))&(upper>lower)
    finite=jnp.all(jnp.isfinite(jnp.asarray((threshold,lower,upper,hb*(dml+dmp)))))
    status=jnp.where(~valid,Status.INVALID_INPUT,
                    jnp.where(~finite,Status.UNQUALIFIED,
                              jnp.where(active,Status.OK,Status.PHYSICAL_ZERO)))
    lower=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(active,lower,0.),jnp.nan)
    upper=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(active,upper,0.),jnp.nan)
    return EnergyBounds(lower,upper,status,
                        jnp.where(valid,Status.UNQUALIFIED,Status.INVALID_INPUT))


def transfer_bounds(energy, lepton_energy, *, target_mass, lepton_mass,
                    direct_lepton_mass,direct_pion_mass,hbar,current,constants):
    """Intersect massive physical cosine support with native epsilon<x<1-epsilon.

    The physical invariant is Q²=2E(El-p*cosine)-ml². This analytic boundary
    formula is a separate support construction, not a bit-exact replacement
    for the wrapper's literal four-vector evaluation at a sampled point.
    """
    e,el,ml=map(jnp.asarray,(energy,lepton_energy,lepton_mass))
    bounds=energy_bounds(e,target_mass=target_mass,lepton_mass=ml,
                         direct_lepton_mass=direct_lepton_mass,
                         direct_pion_mass=direct_pion_mass,hbar=hbar,
                         current=current,constants=constants)
    valid=(bounds.value_status!=Status.INVALID_INPUT)&jnp.isfinite(el)&(el>=0)
    # Safe inactive radical avoids undefined reverse derivatives below ml.
    regular=el>ml
    momentum=jnp.sqrt(jnp.where(regular,el*el-ml*ml,1.))
    nu=e-el
    lower=jnp.maximum(2*e*(el-momentum)-ml*ml,
                      2*nu*constants.nucleon_mass*constants.epsilon)
    upper=jnp.minimum(2*e*(el+momentum)-ml*ml,
                      2*nu*constants.nucleon_mass*(1-constants.epsilon))
    interior=((bounds.value_status==Status.OK)&(el>=bounds.lower)
              &(el<=bounds.upper)&regular)
    supported=interior&(upper>lower)
    finite=jnp.all(jnp.isfinite(jnp.asarray((lower,upper,momentum))))
    unqualified=(bounds.value_status==Status.UNQUALIFIED)|(interior&~finite)
    status=jnp.where(~valid,Status.INVALID_INPUT,
                    jnp.where(unqualified,Status.UNQUALIFIED,
                              jnp.where(supported,Status.OK,Status.PHYSICAL_ZERO)))
    return TransferBounds(jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(supported,lower,0.),jnp.nan),
                          jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(supported,upper,0.),jnp.nan),
                          jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(supported,momentum,1.),jnp.nan),
                          status,jnp.where(valid,Status.UNQUALIFIED,Status.INVALID_INPUT))


def unit_square(energy,u,v,**options):
    """Map open unit-square nodes to El,cosine with dEl dcosine measure.

    Q² is linear in v, with the absolute Jacobian dQ²/(2E*p). The outgoing
    density already integrates both azimuths and pion angles; no additional
    2*pi factor belongs here. This raw chart has no quadrature certificate.
    """
    e,u,v=map(jnp.asarray,(energy,u,v))
    b=energy_bounds(e,**options)
    el=b.lower+(b.upper-b.lower)*u
    # Preserve the original numerical failure instead of reclassifying its
    # NaN output as malformed caller input in the child chart.
    q=transfer_bounds(e,jnp.where(b.value_status<=Status.PHYSICAL_ZERO,el,0.),**options)
    q2=q.lower+(q.upper-q.lower)*v
    denom=2*jnp.where(e>0,e,1.)*q.momentum
    cosine=(2*e*el-options['lepton_mass']**2-q2)/denom
    measure=(b.upper-b.lower)*(q.upper-q.lower)/denom
    invalid=((b.value_status==Status.INVALID_INPUT)|(q.value_status==Status.INVALID_INPUT)
             |~jnp.isfinite(u)|~jnp.isfinite(v)|(u<=0)|(u>=1)|(v<=0)|(v>=1))
    active=(b.value_status==Status.OK)&(q.value_status==Status.OK)
    finite=jnp.all(jnp.isfinite(jnp.asarray((el,cosine,q2,measure))))
    failed=(b.value_status==Status.UNQUALIFIED)|(q.value_status==Status.UNQUALIFIED)
    status=jnp.where(invalid,Status.INVALID_INPUT,
                    jnp.where(failed,Status.UNQUALIFIED,
                    jnp.where(~active,Status.PHYSICAL_ZERO,
                              jnp.where(finite&(measure>0),Status.OK,Status.UNQUALIFIED))))
    return Point(el,cosine,q2,jnp.where(status==Status.PHYSICAL_ZERO,0.,
                                      jnp.where(status==Status.OK,measure,jnp.nan)),
                 status,jnp.where(invalid,Status.INVALID_INPUT,Status.UNQUALIFIED))
