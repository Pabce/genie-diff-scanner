"""Developing fixed-state Nieves CC tensor and imaginary-Lindhard support.

Literal GENIE NievesQELCCPXSec assignments, attributed to the GENIE and Valencia
implementations. Four-vectors here are (energy, px, py, pz); q tilde is along +z.
This is not a cross section, an RPA closure, or a qualified numerical profile.
"""
from typing import NamedTuple
import jax.numpy as jnp


class ImaginaryLindhard(NamedTuple):
    imaginary: object
    t0: object
    r00: object
    valid: object
    tie: object


def imaginary_lindhard(q0, momentum, kf_n, kf_p, mass, *, is_neutrino):
    """Native relLindhardIm with its literal sign-dependent argument ordering.

    The caller must preserve CNCTCLimUcalc's prior species ordering. A positive
    imaginary result is retained: the owning tensor uses it as a support veto.
    """
    if type(is_neutrino) is not bool:raise TypeError('Static neutrino sign required')
    q0,momentum,kf_n,kf_p,mass=map(jnp.asarray,(q0,momentum,kf_n,kf_p,mass))
    valid=(jnp.isfinite(q0)&jnp.isfinite(momentum)&(momentum>jnp.abs(q0))
           &jnp.isfinite(kf_n)&(kf_n>=0)&jnp.isfinite(kf_p)&(kf_p>=0)
           &jnp.isfinite(mass)&(mass>0))
    q=jnp.where(valid,momentum,1.);energy=jnp.where(valid,q0,0.);m=jnp.where(valid,mass,1.)
    kn=jnp.where(valid,kf_n,.2);kp=jnp.where(valid,kf_p,.2)
    first,second=(kn,kp) if is_neutrino else (kp,kn)
    ef1=jnp.sqrt(m*m+first*first);ef2=jnp.sqrt(m*m+second*second)
    transfer=energy*energy-q*q
    lower=(-energy+q*jnp.sqrt(1-4*m*m/transfer))/2
    eps=jnp.maximum(jnp.maximum(m,ef2-energy),lower)
    value=-m*m/(2*jnp.pi*q)*(ef1-eps)
    t0=(ef1+eps)/2;r00=(ef1*ef1+eps*eps+ef1*eps)/3
    tie=((m==ef2-energy)&(m>=lower))|((m==lower)&(m>=ef2-energy))|((ef2-energy==lower)&(lower>=m))
    return ImaginaryLindhard(jnp.where(valid,value,jnp.nan),jnp.where(valid,t0,jnp.nan),
                             jnp.where(valid,r00,jnp.nan),valid,valid&tie)


class Contraction(NamedTuple):
    value: object
    elements: object  # A00,A03,A33,A11,A22,Im(A12)
    valid: object


def contraction(neutrino,initial_on_shell,lepton,q0,momentum,mass,form_factors,
                *,probe_sign,polarization=(1.,1.,1.)):
    """Native six retained tensor entries at explicit supplied polarization.

    form_factors is the LS (F1V,xiF2V,FA,Fp), evaluated using the physical hit
    mass. ``mass`` is the separate mean initial/final tensor mass. The caller
    owns all physical support, rotations, imU veto and numerical acceptance.
    Finite negative contractions are retained without clamping.
    """
    if probe_sign not in (-1,1) or type(probe_sign) is not int:raise ValueError('Static neutrino sign +/-1 required')
    k,p,l,ff,c=map(jnp.asarray,(neutrino,initial_on_shell,lepton,form_factors,polarization))
    if any(a.shape!=(4,) for a in (k,p,l,ff)) or c.shape!=(3,):raise ValueError('One four-vector/FF tuple and three polarization factors required')
    q0,momentum,mass=map(jnp.asarray,(q0,momentum,mass))
    if any(v.ndim for v in (q0,momentum,mass)):raise ValueError('Scalar transfer and tensor mass required')
    valid=(jnp.all(jnp.isfinite(k))&jnp.all(jnp.isfinite(p))&jnp.all(jnp.isfinite(l))
           &jnp.all(jnp.isfinite(ff))&jnp.all(jnp.isfinite(c))&jnp.all(c>=0)
           &jnp.isfinite(q0)&jnp.isfinite(momentum)&(momentum>jnp.abs(q0))
           &jnp.isfinite(mass)&(mass>0))
    m=jnp.where(valid,mass,1.);dq=jnp.where(valid,momentum,1.);q0=jnp.where(valid,q0,0.)
    q2=q0*q0-dq*dq;m2=m*m;dq2=dq*dq;q02=q0*q0
    f1,f2,fa,fp=ff*jnp.asarray((.5,.5,-1.,-1.))/jnp.asarray((1.,1.,1.,m))
    cn,ct,cl=c;f12=f1*f1;f22=f2*f2;fa2=fa*fa;fp2=fp*fp
    p0,px,py,pz=p;r00=p0*p0;r03=p0*pz;r33=pz*pz
    pseudoscalar=2*cl*fp2*q2+8*fa*fp*cl*m
    a00=(16*f12*(2*r00*cn+2*q0*p0+q2/2)
         +2*q2*f22*(4-4*r00/m2-4*q0*p0/m2-q02*(4/q2+1/m2))
         +4*fa2*(2*r00+2*q0*p0+q2/2-2*m2)
         -pseudoscalar*q02-16*f1*f2*(-q2+q02)*cn)
    a03=(16*f12*((2*r03+p0*dq)*cn+pz*q0)
         +2*q2*f22*(-4*r03/m2-2*(dq*p0+q0*pz)/m2-dq*q0*(4/q2+1/m2))
         +4*fa2*((2*r03+dq*p0)*cl+q0*pz)
         -pseudoscalar*dq*q0-16*f1*f2*dq*q0)
    a33=(16*f12*(2*r33+2*dq*pz-q2/2)
         +2*q2*f22*(-4-4*r33/m2-4*dq*pz/m2-dq2*(4/q2+1/m2))
         +4*fa2*(2*r33+2*dq*pz-q2/2+2*cl*m2)
         -pseudoscalar*dq2-16*f1*f2*(q2+dq2))
    def transverse(component):
        square=component*component
        return (16*f12*(2*square-q2/2)+2*q2*f22*(-4*ct-4*square/m2)
                +4*fa2*(2*square-q2/2+2*ct*m2)-16*f1*f2*ct*q2)
    a11,a22=transverse(px),transverse(py)
    imaginary=probe_sign*16*fa*(f2+f1)*(-dq*p0*ct+q0*pz)
    kl=k[0]*l[0]-jnp.dot(k[1:],l[1:])
    l00=2*k[0]*l[0]-kl;l03=-l[0]*k[3]-l[3]*k[0]
    l33=2*k[3]*l[3]+kl;l11=2*k[1]*l[1]+kl;l22=2*k[2]*l[2]+kl
    il12=l[3]*k[0]-l[0]*k[3]
    value=l00*a00+2*l03*a03+l33*a33+l11*a11+l22*a22+2*il12*imaginary
    elements=jnp.stack((a00,a03,a33,a11,a22,imaginary));valid=valid&jnp.isfinite(value)&jnp.all(jnp.isfinite(elements))
    return Contraction(jnp.where(valid,value,jnp.nan),jnp.where(valid,elements,jnp.nan),valid)
