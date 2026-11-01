"""Developing native Nieves PrintDebugData averaged-tensor dependency.

Literal GENIE NievesQELCCPXSec tensor assignments. Four-vectors are energy first
and the effective momentum transfer points along +z. The optional selector is
not merely logging: it replaces initial momentum products by Lindhard moments.
The undefined native free/OnShell debug branch is explicitly outside scope.
"""
import jax.numpy as jnp
from .nuclear_nieves_tensor import Contraction


def contraction(neutrino,lepton,q0,momentum,mass,form_factors,t0,r00,
                *,probe_sign,polarization=(1.,1.,1.)):
    """Literal six-entry tensor for supplied native averaged moments.

    Only bound-nucleus, assume-free=False PrintDebugData=True callers have a
    defined native moment law. The caller supplies relLindhardIm's t0/r00 and
    owns its imU veto, provider ordering, RPA choices and physical support.
    Negative finite tensor contractions and transverse moments are retained.
    This helper does not integrate a nuclear state or supply a cross section.
    """
    if probe_sign not in (-1,1) or type(probe_sign) is not int:raise ValueError('Static neutrino sign +/-1 required')
    k,l,ff,c=map(jnp.asarray,(neutrino,lepton,form_factors,polarization))
    if any(a.shape!=(4,) for a in (k,l,ff)) or c.shape!=(3,):raise ValueError('Two four-vectors, four FFs and three polarization factors required')
    q0,momentum,mass,t0,r00=map(jnp.asarray,(q0,momentum,mass,t0,r00))
    if any(v.ndim for v in (q0,momentum,mass,t0,r00)):raise ValueError('Scalar transfer, tensor mass and averaged moments required')
    valid=(jnp.all(jnp.isfinite(k))&jnp.all(jnp.isfinite(l))&jnp.isfinite(t0)&jnp.isfinite(r00)
           &jnp.all(jnp.isfinite(ff))&jnp.all(jnp.isfinite(c))&jnp.all(c>=0)
           &jnp.isfinite(q0)&jnp.isfinite(momentum)&(momentum>jnp.abs(q0))
           &jnp.isfinite(mass)&(mass>0))
    m=jnp.where(valid,mass,1.);dq=jnp.where(valid,momentum,1.);q0=jnp.where(valid,q0,0.)
    q2=q0*q0-dq*dq;m2=m*m;dq2=dq*dq;q02=q0*q0
    f1,f2,fa,fp=ff*jnp.asarray((.5,.5,-1.,-1.))/jnp.asarray((1.,1.,1.,m))
    cn,ct,cl=c;f12=f1*f1;f22=f2*f2;fa2=fa*fa;fp2=fp*fp
    p0=t0;pz=(q2/2+q0*t0)/dq
    ar=r00-m2;br=(q2*q2+4*r00*q02+4*q2*q0*t0)/(4*dq2)
    gamma=(ar-br)/2;delta=(-ar+3*br)/(2*dq2)
    r03=(q2*t0/2+q0*r00)/dq;r33=gamma+delta*dq2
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
    def transverse(square):
        return (16*f12*(2*square-q2/2)+2*q2*f22*(-4*ct-4*square/m2)
                +4*fa2*(2*square-q2/2+2*ct*m2)-16*f1*f2*ct*q2)
    a11,a22=transverse(gamma),transverse(gamma)
    imaginary=probe_sign*16*fa*(f2+f1)*(-dq*p0*ct+q0*pz)
    kl=k[0]*l[0]-jnp.dot(k[1:],l[1:])
    l00=2*k[0]*l[0]-kl;l03=-l[0]*k[3]-l[3]*k[0]
    l33=2*k[3]*l[3]+kl;l11=2*k[1]*l[1]+kl;l22=2*k[2]*l[2]+kl
    il12=l[3]*k[0]-l[0]*k[3]
    value=l00*a00+2*l03*a03+l33*a33+l11*a11+l22*a22+2*il12*imaginary
    elements=jnp.stack((a00,a03,a33,a11,a22,imaginary));valid=valid&jnp.isfinite(value)&jnp.all(jnp.isfinite(elements))
    return Contraction(jnp.where(valid,value,jnp.nan),jnp.where(valid,elements,jnp.nan),valid)
