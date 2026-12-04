"""Exact incoming-beam COM angular coordinates for fixed nuclear CC QE states.

At fixed true Q², the lab lepton energy is affine in cos(phi). Native Pauli,
de Forest energy-transfer and spacelike-transfer cuts therefore give explicit
azimuth intervals. This module initially supplies the coordinate map/support;
a numerically accepted angular total requires separate moving-panel refinement.
"""
from typing import NamedTuple
import jax.numpy as jnp
from . import nuclear_qel_com as q,free_weak as w
from .free_weak_com import _positive_sqrt
from ..core.contracts import Prediction,Status,Measure

MEASURE=Measure(('Q2','phi_beam_star'),'GeV^-4','per_nucleus',support_description='Fixed nuclear-state native COM measure after exact solid-angle rotation; no initial-state average')

class BeamFrame(NamedTuple):
    beta: object
    beam_axis: object
    x_axis: object
    y_axis: object
    q2_center: object
    q2_slope: object
    q2_low: object
    q2_high: object
    lepton_energy_star: object
    pstar: object
    gamma: object
    beta_parallel: object
    beta_perpendicular: object
    total_energy: object
    energy_shift: object
    above_threshold: object
    valid: object

class AngularPoint(NamedTuple):
    native_cosine: object
    native_phi: object
    lepton: object
    recoil: object
    lab_energy_center: object
    lab_energy_width: object
    active: object

class AzimuthInterval(NamedTuple):
    low: object
    high: object
    nonempty: object
    lab_energy_low: object
    lab_energy_high: object
    # Reflection through the beam/boost plane gives an equal second interval.
    multiplicity: object
    valid: object


def frame(state,spec,energy,*,initial_mass=None,final_mass=None,lepton_mass=None,q2_min=w.NATIVE_Q2_MIN):
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    k=q.kinematics(state,spec,energy,0.,0.,initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=q2_min)
    total=k.hit+jnp.array([0.,0.,energy,energy]);beta=total[:3]/total[3]
    b2=jnp.dot(beta,beta);beta=jnp.where(b2<1,beta,jnp.zeros(3));gamma=1/jnp.sqrt(1-jnp.dot(beta,beta))
    beam=q._boost(jnp.array([0.,0.,energy]),energy,-beta);axis=beam[:3]/jnp.linalg.norm(beam[:3])
    parallel=jnp.dot(beta,axis);normal=jnp.cross(axis,beta);perp_norm=_positive_sqrt(jnp.dot(normal,normal))
    # A collinear boost has no preferred scattering-plane azimuth; the x-axis
    # below is a declared convention. Integrated observables require a limit
    # check before promoting derivatives transverse to that special branch.
    transverse=jnp.cross(normal,axis)/jnp.where(perp_norm>0,perp_norm,1.)
    transverse=jnp.where(perp_norm>0,transverse,jnp.array([1.,0.,0.]))
    y_axis=jnp.cross(axis,transverse)
    el=(k.sqrt_s*k.sqrt_s-mf*mf+ml*ml)/(2*k.sqrt_s)
    center=2*beam[3]*el-ml*ml;slope=2*beam[3]*k.pstar
    shift=jnp.sqrt(mi*mi+jnp.dot(k.hit[:3],k.hit[:3]))-k.hit[3]
    valid=k.bound.valid&jnp.isfinite(energy)&(energy>0)&jnp.isfinite(mf)&(mf>0)&jnp.isfinite(ml)&(ml>=0)&jnp.isfinite(q2_min)&(q2_min>=0)
    return BeamFrame(beta,axis,transverse,y_axis,center,slope,k.q2_low,k.q2_high,el,k.pstar,gamma,parallel,perp_norm,total[3],shift,k.above_threshold,valid)


def point(f,energy,q2,phi,final_mass):
    active=f.above_threshold&(q2>=f.q2_low)&(q2<=f.q2_high)&(q2>0)
    safe_q2=jnp.where(active,q2,f.q2_center)
    cosine=(f.q2_center-safe_q2)/jnp.where(f.q2_slope>0,f.q2_slope,1.)
    sine=_positive_sqrt(1-cosine*cosine)
    direction=cosine*f.beam_axis+sine*(jnp.cos(phi)*f.x_axis+jnp.sin(phi)*f.y_axis)
    lepton=q._boost(f.pstar*direction,f.lepton_energy_star,f.beta)
    recoil=q._boost(-f.pstar*direction,jnp.sqrt(f.pstar*f.pstar+final_mass*final_mass),f.beta)
    bnorm=_positive_sqrt(jnp.dot(f.beta,f.beta));b=f.beta/jnp.where(bnorm>0,bnorm,1.);bx,by,bz=b;den=jnp.where(1+bz>0,1+bz,1.)
    ex=jnp.array([1-bx*bx/den,-bx*by/den,-bx]);ey=jnp.array([-bx*by/den,1-by*by/den,-by]);ez=jnp.where(bnorm>0,b,jnp.array([0.,0.,1.]))
    backwards=(bx==0)&(by==0)&(bz<0);ex=jnp.where(backwards,jnp.array([-1.,0.,0.]),ex);ey=jnp.where(backwards,jnp.array([0.,1.,0.]),ey)
    native_cos=jnp.clip(jnp.dot(direction,ez),-1.,1.)
    native_phi=jnp.arctan2(jnp.dot(direction,ey),jnp.dot(direction,ex))
    a=f.gamma*(f.lepton_energy_star+f.pstar*f.beta_parallel*cosine)
    b=f.gamma*f.pstar*f.beta_perpendicular*sine
    return AngularPoint(native_cos,native_phi,lepton,recoil,a,b,active)


def _clipped_acos(x):
    inside=(x>-1)&(x<1)
    return jnp.where(x>=1,0.,jnp.where(x<=-1,jnp.pi,jnp.arccos(jnp.where(inside,x,0.))))


def azimuth_interval(f,state,spec,energy,q2,*,final_mass=None):
    """One reflection-related interval in [0,pi], with multiplicity two.

    Bound q0-tilde and Q²-tilde inequalities are strict. Endpoint inclusion
    does not alter the continuous measure; exact interval topology boundaries
    are not asserted to have two-sided derivatives.
    """
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    p=point(f,energy,q2,0.,mf);lower=jnp.asarray(-jnp.inf);upper=jnp.asarray(jnp.inf)
    if spec.binding_mode!='OnShell':
        upper=jnp.minimum(upper,energy-f.energy_shift)
        if spec.do_pauli:upper=jnp.minimum(upper,f.total_energy-jnp.sqrt(mf*mf+state.pauli_kf*state.pauli_kf))
    eps=f.energy_shift;safe_eps=jnp.where(eps!=0,eps,1.)
    spacelike=energy+(q2-eps*eps)/(2*safe_eps)
    upper=jnp.where(eps>0,jnp.minimum(upper,spacelike),upper)
    lower=jnp.where(eps<0,jnp.maximum(lower,spacelike),lower)
    width=p.lab_energy_width;safe_width=jnp.where(width>0,width,1.)
    # Absent bounds must not feed infinity into an inactive AD quotient.
    finite_lower=jnp.isfinite(lower);finite_upper=jnp.isfinite(upper)
    lo=jnp.where(finite_lower,(jnp.where(finite_lower,lower,p.lab_energy_center)-p.lab_energy_center)/safe_width,-2.)
    hi=jnp.where(finite_upper,(jnp.where(finite_upper,upper,p.lab_energy_center)-p.lab_energy_center)/safe_width,2.)
    low_phi=_clipped_acos(hi);high_phi=_clipped_acos(lo)
    valid=f.valid&jnp.isfinite(q2)&(q2>=0)
    if spec.do_pauli and spec.binding_mode!='OnShell':valid=valid&jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    nonempty=p.active&valid&(low_phi<high_phi)
    collinear=(p.lab_energy_center>lower)&(p.lab_energy_center<upper)
    low_phi=jnp.where(width>0,low_phi,0.);high_phi=jnp.where(width>0,high_phi,jnp.pi)
    nonempty=jnp.where(width>0,nonempty,p.active&valid&collinear)
    return AzimuthInterval(jnp.where(valid,jnp.where(nonempty,low_phi,0.),jnp.nan),jnp.where(valid,jnp.where(nonempty,high_phi,0.),jnp.nan),nonempty,lower,upper,jnp.asarray(2.),valid)


def differential(parameters,state,spec,energy,q2,phi,*,initial_mass=None,final_mass=None,lepton_mass=None,gf=w.FERMI_CONSTANT,pion_mass=w.CHARGED_PION_MASS,q2_min=w.NATIVE_Q2_MIN,form_factors=None):
    """Native dσ/(dQ² dphi_beam*) with exact Jacobian 1/(2 E_beam* p*)."""
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    options=dict(initial_mass=initial_mass,final_mass=final_mass,lepton_mass=lepton_mass,q2_min=q2_min)
    f=frame(state,spec,energy,**options);p=point(f,energy,q2,phi,mf)
    native=q.differential(parameters,state,spec,energy,p.native_cosine,p.native_phi,**options,gf=gf,pion_mass=pion_mass,form_factors=form_factors)
    valid=f.valid&jnp.isfinite(q2)&(q2>=0)&jnp.isfinite(phi)&(native.value_status[0]!=Status.INVALID_INPUT)
    value=jnp.where(valid,jnp.where(p.active,native.total/jnp.where(f.q2_slope>0,f.q2_slope,1.),0.),jnp.nan)
    status=jnp.where(valid,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK),Status.INVALID_INPUT)
    boundary=(q2==f.q2_low)|(q2==f.q2_high)|(f.beta_perpendicular==0)
    gradient=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,native.gradient_status[0]))
    return Prediction(jnp.atleast_1d(value),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
