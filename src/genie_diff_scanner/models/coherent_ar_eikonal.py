"""Literal Alvarez–Ruso pion distortion on its native 20-point optical path.

Pion energy and masses use fm^-1; positions use fm. This is a dependency,
not a coherent cross section. Numerical convergence and regular derivatives
require external qualification. No native callback or fixed physics cache.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from . import coherent_ar_nucleus as nucleus


class Constants(NamedTuple):
    hbar: object
    nucleon_mass: object
    charged_pion_mass: object
    delta_mass: object
    rho0: object
    fstar: object


class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object


def _qcm(s,mn,mpi):
    return jnp.sqrt(((s-mpi*mpi-mn*mn)**2-4*mpi*mpi*mn*mn)/(4*s))


def _medium(s,pf,ratio,omega,*,pion_mass,constants):
    c=constants;mn=c.nucleon_mass;mpi=c.charged_pion_mass;hb=c.hbar*1000
    active=s>(mn+mpi)**2
    ss=jnp.where(active,s,(mn+mpi+1.)**2)
    q=_qcm(ss,mn,mpi)
    free=(c.fstar/mpi)**2*mn*q**3/(6*jnp.pi*jnp.sqrt(ss))
    # Native q/pf infinity at vacuum has a finite value but no finite AD path.
    # Evaluate equivalent inverse powers in the r>1 branch, with safe inactive
    # arguments so vacuum does not produce an infinity-times-zero tangent.
    low=q<=pf;safe_pf=jnp.where(low,pf,1.);r=q/safe_pf
    inverse=pf/q
    factor=jnp.where(low,34./35*r-22./105*r**3,
                     1.-2./5*inverse**2+9./35*inverse**4-2./21*inverse**6)
    blocked=jnp.where(active,free*factor,0.)
    ome=jnp.clip(omega,pion_mass+85./hb,pion_mass+315./hb)
    x=ome/pion_mass-1
    def cc(a,b,d):return a*x*x+b*x+d
    cq=cc(-5.19,15.35,2.06)/hb;ca2=cc(1.06,-6.64,22.66)/hb
    ca3=cc(-13.46,46.17,-20.34)/hb
    low_x=85./hb/pion_mass
    low_c=-13.46*low_x*low_x+46.17*low_x-20.34
    ca3=jnp.where(ome<=pion_mass+85./hb,low_c/85.*(ome-pion_mass),ca3)
    alpha=cc(.382,-1.322,1.466);beta=cc(-.038,.204,.613)
    safe_ratio=jnp.where(ratio>0,ratio,1.)
    imaginary=-(cq*safe_ratio**alpha+ca2*safe_ratio**beta+ca3*safe_ratio**(2*beta))
    return blocked,jnp.where(ratio>0,imaginary,0.)


def pion_self_energy(protons,neutrons,omega,momentum,*,pion_mass,constants):
    """Raw native optical self energy; supplied density is density of centres."""
    c=constants;mn=c.nucleon_mass;mpi=c.charged_pion_mass
    rho=protons+neutrons;ratio=rho/c.rho0
    pf=jnp.cbrt(3*jnp.pi*jnp.pi/2*rho)
    s=mn*mn+mpi*mpi+2*omega*(mn+3./5*pf*pf/2/mn);root=jnp.sqrt(s)
    gamma,imag=_medium(s,pf,ratio,omega,pion_mass=pion_mass,constants=c)
    re=-53./(c.hbar*1000.);delta=c.delta_mass
    pe=-1./6/jnp.pi*c.fstar*c.fstar/(mpi*mpi)*(
        protons/(root-delta-re*2*neutrons/c.rho0+1j*(gamma/2-imag))+
        neutrons/3/(root-delta-re*2./3*(2*neutrons+protons)/c.rho0+1j*(gamma/2-imag))+
        neutrons/(-root-delta+2*mn-re*2*protons/c.rho0)+
        protons/3/(-root-delta+2*mn-re*2./3*(2*protons+neutrons)/c.rho0))
    efe=4*jnp.pi*mn*mn/s*pe/(1+4*jnp.pi*.63*pe)
    return -efe*(1-.5*omega/mn)*momentum*momentum/(1+efe*(1-.5*omega/mn))


def element(radius,cosine,energy,*,mass_number,charge,geometry,pion_mass,constants,normalization_rule):
    """Complex wavefunction at one or broadcast points; energy in fm^-1.

    The pion in the optical potential is charged even for a neutral final
    pion: native omega = energy - final_pion_mass + charged_pion_mass.
    No threshold continuation or outside-forward-path policy is invented.
    """
    if not isinstance(charge,int) or not 0<=charge<=mass_number:
        raise ValueError('Integer 0 <= Z <= A required')
    c=constants;r,co,e=jnp.broadcast_arrays(radius,cosine,energy)
    finite=jnp.isfinite(r)&jnp.isfinite(co)&jnp.isfinite(e)&jnp.isfinite(pion_mass)
    finite &= jnp.all(jnp.isfinite(jnp.asarray(c)))
    valid=finite&(r>=0)&(abs(co)<=1)&(pion_mass>0)&jnp.all(jnp.asarray(c)>0)
    za=r*co;omega=(e-pion_mass)*(c.hbar*1000)/(c.hbar*1000)+c.charged_pion_mass
    momentum2=omega*omega-c.charged_pion_mass**2
    supported=(e>pion_mass)&(za<geometry.radius_max)&(momentum2>0)
    pp=jnp.sqrt(jnp.where(supported,momentum2,1.))
    be2=r*r*(1-co*co)
    y,w=nucleus.native_rule20();half=(geometry.radius_max-za)/2;origin=za+half
    left=origin[...,None]-half[...,None]*y;right=2*origin[...,None]-left
    positions=jnp.concatenate((left,right[...,::-1]),axis=-1)
    rr=jnp.sqrt(jnp.maximum(be2[...,None]+positions*positions,0.))
    dens=nucleus.density(rr,mass_number=mass_number,geometry=geometry,rule=normalization_rule)
    dc=dens.centres
    optical=pion_self_energy(dc*charge/mass_number,dc*(mass_number-charge)/mass_number,
                            omega[...,None],pp[...,None],pion_mass=pion_mass,constants=c)/(2*pp[...,None])
    # Native left/right pair sum followed by sequential accumulation.
    pairs=(optical[...,:10]+optical[...,10:][...,::-1])*w
    integrated=jax.lax.fori_loop(0,10,lambda i,v:v+pairs[...,i],jnp.zeros_like(pairs[...,0]))*half
    value=jnp.exp(-1j*(pp*za+integrated))
    invalid=~valid|jnp.any(dens.value_status==Status.INVALID_INPUT,axis=-1)
    good=supported&jnp.all(dens.value_status==Status.OK,axis=-1)&jnp.isfinite(value)
    status=jnp.where(invalid,Status.INVALID_INPUT,jnp.where(good,Status.OK,Status.UNQUALIFIED))
    return Result(jnp.where(status==Status.OK,value,jnp.nan+1j*jnp.nan),status,
                  jnp.where(status==Status.OK,Status.UNQUALIFIED,status))
