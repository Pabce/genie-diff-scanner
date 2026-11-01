"""Developing literal Nieves RPA dependencies; no numerical qualification.

GENIE b230cbdd NievesQELCCPXSec, adapted by GENIE from the Valencia routines.
Complex logarithm branches and asymptotic expansion interfaces are retained;
no smoothing, density substitution or singular-value regularization is used.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .nuclear_nieves_tensor import imaginary_lindhard


class DeltaConstants(NamedTuple):
    nucleon: float=4.7592
    delta: float=6.2433
    pion: float=.7045
    coupling: float=2.13


class ComplexResult(NamedTuple):
    value: object
    valid: object
    tie: object


def _real_piece(q0,qm,kf,m):
    q2=q0*q0-qm*qm;m2=m*m;ef=jnp.sqrt(m2+kf*kf)
    ds=jnp.sqrt(1-4*m2/q2)
    minus=jnp.sqrt(m2+(kf-qm)**2);plus=jnp.sqrt(m2+(kf+qm)**2)
    l1=jnp.log((kf+ef)/m)
    l2=jnp.log(jnp.abs((ef+q0-minus)/(ef+q0-plus)))+jnp.log(jnp.abs((ef+q0+minus)/(ef+q0+plus)))
    l3=jnp.log(jnp.abs(((2*kf+q0*ds)**2-qm*qm)/((2*kf-q0*ds)**2-qm*qm)))
    l3+=jnp.log(jnp.abs(((kf-ef*ds)**2-4*m2*m2*qm*qm/(q2*q2))/((kf+ef*ds)**2-4*m2*m2*qm*qm/(q2*q2))))
    return 16*m2*(-l1/(16*jnp.pi**2)+l2*(2*ef+q0)/(32*jnp.pi**2*qm)-l3*ds/(64*jnp.pi**2))


def relativistic_lindhard(q0,momentum,kf,mass,*,hbarc,is_neutrino):
    """Native real Lindhard sum plus twice the symmetric imaginary part."""
    data=jnp.asarray((q0,momentum,kf,mass,hbarc))
    if data.shape!=(5,):raise ValueError('Scalar Lindhard inputs required')
    valid=jnp.all(jnp.isfinite(data))&(momentum>jnp.abs(q0))&(kf>=0)&(mass>0)&(hbarc>0)
    x=jnp.where(valid,data,jnp.asarray((.1,.6,.22,.94,.197)))
    q,dq,k,m,h=x
    real=(_real_piece(q/h,dq/h,k/h,m/h)+_real_piece(-q/h,dq/h,k/h,m/h))*h*h
    im=imaginary_lindhard(q,dq,k,k,m,is_neutrino=is_neutrino)
    value=real+2j*im.imaginary;valid=valid&im.valid&jnp.isfinite(value)
    return ComplexResult(jnp.where(valid,value,jnp.nan+1j*jnp.nan),valid,im.tie)


def _width(invariant,constants):
    m,md,mpi,f=constants;threshold=(m+mpi)**2
    def open_width(s):
        root=jnp.sqrt(s);q=jnp.sqrt(s*s+mpi**4+m**4-2*(s*mpi*mpi+s*m*m+mpi*mpi*m*m))/(2*root)
        return (1/3)*(1/(4*jnp.pi))*f*f*q**3/root*(m+jnp.sqrt(m*m+q*q))/(mpi*mpi)
    return jax.lax.cond(invariant>threshold,open_width,lambda _:jnp.asarray(0.),invariant)


def _p_zeta(z):
    """Three native complex branches; exact interfaces remain explicit."""
    return jax.lax.cond(jnp.abs(z)>50,
        lambda z:2/(3*z)+2/(15*z*z*z),
        lambda z:jax.lax.cond(jnp.abs(z)<1e-2,
            lambda z:2*z-(2/3)*z*z*z-1j*jnp.pi/2*(1-z*z),
            lambda z:z+(1-z*z)*jnp.log((z+1)/(z-1))/2,z),z)


def delta_lindhard(q0,momentum,density,kf,*,hbarc,constants=DeltaConstants()):
    """Native Delta-hole function; its three masses are literal fm^-1 inputs."""
    data=jnp.asarray((q0,momentum,density,kf,hbarc,*constants))
    if data.shape!=(9,):raise ValueError('Scalar Delta-Lindhard inputs required')
    valid=jnp.all(jnp.isfinite(data))&(momentum>0)&(density>=0)&(kf>0)&(hbarc>0)&jnp.all(jnp.asarray(constants)>0)
    x=jnp.where(valid,data,jnp.asarray((.1,.6,.1,.22,.197,*DeltaConstants())))
    q0,dq,rho,kf,h,m,md,mpi,f=x;constants=DeltaConstants(m,md,mpi,f)
    q=q0/h;p=dq/h;k=kf/h;ef=jnp.sqrt(m*m+.6*k*k)
    invariant=m*m+q*q-p*p+2*q*ef;reverse=m*m+q*q-p*p-2*q*ef
    width=_width(invariant,constants);width_reverse=_width(reverse,constants)
    z=md/(p*k)*(q-p*p/(2*md)-(md-m)+1j*width/2)
    zp=md/(p*k)*(-q-p*p/(2*md)-(md-m)+1j*width_reverse/2)
    value=(2/3)*rho*md/(p*k)*(_p_zeta(z)+_p_zeta(zp))*f*f*h*h
    valid=valid&jnp.isfinite(value)
    tie=(invariant==(m+mpi)**2)|(reverse==(m+mpi)**2)|(jnp.abs(z)==50)|(jnp.abs(z)==1e-2)|(jnp.abs(zp)==50)|(jnp.abs(zp)==1e-2)
    return ComplexResult(jnp.where(valid,value,jnp.nan+1j*jnp.nan),valid,valid&tie)


class Polarization(NamedTuple):
    coefficients: object
    imaginary: object
    t0: object
    r00: object
    valid: object
    tie: object


def polarization(q0,momentum,density,central_density,kf_initial,kf_final,mass,*,
                 hbarc,pion_mass,is_neutrino,delta_constants=DeltaConstants()):
    """Native CNCTCLimUcalc for explicit nuclear densities/ordered kF pair.

    density and central_density are per-volume A*rho(r), in fm^-3. The species
    inputs preserve CNCTCL's prior initial/final ordering before relLindhardIm's
    sign-dependent swap. This function neither applies the positive-imU veto
    nor performs the owning RPA=false reset; those are tensor-call policies.
    """
    data=jnp.asarray((q0,momentum,density,central_density,kf_initial,kf_final,mass,hbarc,pion_mass))
    if data.shape!=(9,):raise ValueError('Scalar nuclear polarization inputs required')
    valid=jnp.all(jnp.isfinite(data))&(momentum>jnp.abs(q0))&(density>=0)&(central_density>0)&(kf_initial>=0)&(kf_final>=0)&(mass>0)&(hbarc>0)&(pion_mass>0)
    x=jnp.where(valid,data,jnp.asarray((.1,.6,.1,.16,.22,.22,.94,.197,.139)))
    q,dq,rho,rho0,first,second,m,h,mpi=x
    imaginary=imaginary_lindhard(q,dq,first,second,m,is_neutrino=is_neutrino)
    kf=(1.5*jnp.pi*jnp.pi*rho)**(1/3)*h
    def active(_):
        rel=relativistic_lindhard(q,dq,kf,m,hbarc=h,is_neutrino=is_neutrino)
        delta=delta_lindhard(q,dq,rho,kf,hbarc=h,constants=delta_constants)
        return rel.value,delta.value,rel.valid&delta.valid,rel.tie|delta.tie
    rel,delta,regular,tie=jax.lax.cond(imaginary.imaginary<0,active,
        lambda _:(jnp.asarray(0j),jnp.asarray(0j),jnp.asarray(True),jnp.asarray(False)),None)
    q2=q*q-dq*dq;fp=(.33*rho/rho0+.45*(1-rho/rho0))*(.380/h)
    vt=.08*4*jnp.pi/(mpi*mpi)*(2*((6.25-.5929)/(6.25-q2))**2*dq*dq/(q2-.5929)+.63)
    vl=.08*4*jnp.pi/(mpi*mpi)*(((1.44-mpi*mpi)/(1.44-q2))**2*dq*dq/(q2-mpi*mpi)+.63)
    coefficients=jnp.asarray((1/jnp.abs(1-fp*rel/(h*h))**2,
        1/jnp.abs(1-(rel+delta)*vt)**2,1/jnp.abs(1-(rel+delta)*vl)**2))
    valid=valid&imaginary.valid&regular&jnp.all(jnp.isfinite(coefficients))
    tie=valid&(tie|imaginary.tie|(imaginary.imaginary==0))
    return Polarization(jnp.where(valid,coefficients,jnp.nan),jnp.where(valid,imaginary.imaginary,jnp.nan),
        jnp.where(valid,imaginary.t0,jnp.nan),jnp.where(valid,imaginary.r00,jnp.nan),valid,tie)
