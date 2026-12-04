"""Free stationary-nucleon limit of GENIE's LS FullDifferentialXSec.

Source profile: GENIE b230cbdd, LwlynSmithQELCCPXSec::FullDifferentialXSec,
QELUtils::{ComputeFullQELPXSec,EnergyDeltaFunctionSolutionQEL}, NewQELXSec.
Native equations credited to the GENIE Collaboration, Costas Andreopoulos,
Steven Gardiner and contributors. This pure JAX implementation is separate
from the older native dσ/dQ² contraction in free_weak.py.
"""
from __future__ import annotations
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from .free_weak import (FERMI_CONSTANT,CHARGED_PION_MASS,NATIVE_Q2_MIN,
    PROTON_MASS,NEUTRON_MASS,LEPTON_MASSES,cc_parameter_keys,ls_cc_form_factors,
    weak_q2_limits,_valid_inputs,transfer_panels)
from .qel_form_factors import Evaluation


class COMKinematics(NamedTuple):
    q2: object
    lepton_energy: object
    recoil_energy: object
    momentum: object
    sqrt_s: object
    abs_dq2_dcosine: object


def _positive_sqrt(value):
    return jnp.where(value>0,jnp.sqrt(jnp.where(value>0,value,1.)),0.)


def _masses(probe_pdg,hit_pdg,initial_mass,final_mass,lepton_mass):
    if abs(probe_pdg) not in LEPTON_MASSES:raise ValueError('Expected neutrino/antineutrino PDG 12,14,16')
    if hit_pdg!=(2112 if probe_pdg>0 else 2212):raise ValueError('CC QE requires neutrino-neutron or antineutrino-proton')
    return (initial_mass if initial_mass is not None else (NEUTRON_MASS if hit_pdg==2112 else PROTON_MASS),
            final_mass if final_mass is not None else (PROTON_MASS if hit_pdg==2112 else NEUTRON_MASS),
            lepton_mass if lepton_mass is not None else LEPTON_MASSES[abs(probe_pdg)])


def com_kinematics(energy,cosine,initial_mass,final_mass,lepton_mass):
    """Two-body COM boost for an on-shell struck nucleon at rest.

    Q² is affine in the COM lepton cosine. The returned Jacobian is its
    positive absolute slope, in GeV², not the lab lepton angular Jacobian.
    """
    s=initial_mass**2+2*initial_mass*energy;sqrt_s=jnp.sqrt(s)
    estar=(s-final_mass**2+lepton_mass**2)/(2*sqrt_s)
    pstar=_positive_sqrt(estar**2-lepton_mass**2)
    beta=energy/(energy+initial_mass);gamma=(energy+initial_mass)/sqrt_s
    el=gamma*(estar+beta*pstar*cosine)
    en=energy+initial_mass-el
    # gamma*(1-beta)=initial_mass/sqrt_s, avoiding a high-energy subtraction.
    q2=2*energy*initial_mass/sqrt_s*(estar-pstar*cosine)-lepton_mass**2
    slope=2*energy*initial_mass*pstar/sqrt_s
    return COMKinematics(q2,el,en,pstar,sqrt_s,slope)


def _contraction(p,energy,q2,mi,mf,ml,*,probe_pdg,elastic_model,axial_model,kmax,q4_limit,pion_mass,form_factors=None):
    if form_factors is None:
        factors=ls_cc_form_factors(p,q2,mi,elastic_model=elastic_model,axial_model=axial_model,
                                  energy=energy,kmax=kmax,q4_limit=q4_limit,pion_mass=pion_mass)
    else:
        factors=form_factors(p,q2,lab_energy=energy,hit_mass=mi,target_a=1)
        if isinstance(factors,Evaluation):factors=factors.values
    f1,f2,fa,fp=jnp.moveaxis(factors,-1,0)
    mean_mass=(mi+mf)/2;tau=q2/(4*mean_mass**2)
    h1=fa**2*(1+tau)+tau*(f1+f2)**2
    h2=fa**2+f1**2+tau*f2**2
    h3=2*fa*(f1+f2)
    h4=.25*f2**2*(1-tau)+.5*f1*f2+fa*fp-tau*fp**2
    # For a free on-shell target q_tilde=q. These are the exact scalar
    # products in the native contraction; no equal-nucleon-mass assumption.
    el=energy+(mi**2-mf**2-q2)/(2*mi)
    kl=(q2+ml**2)/2
    l1=2*kl*mean_mass**2
    l2=2*mi**2*energy*el-kl*mean_mass**2
    sign=-1 if probe_pdg>0 else 1
    l3=sign*mi*((energy+el)*kl-energy*ml**2)
    l4=-ml**2*kl
    l5=-mi*energy*ml**2
    return 2*(l1*h1+l2*h2+l3*h3+l4*h4+l5*h2)


def _valid(p,energy,mi,mf,ml,q2_min,gf,pion_mass,elastic_model,form_factors=None):
    valid=_valid_inputs(p,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)
    valid=valid&jnp.isfinite(pion_mass)&(pion_mass>0)&(p['QEL-CC-XSecScale']>=0)
    if form_factors is None and elastic_model=='BBA07':valid=valid&(p['AnomMagnMoment-P']!=0)
    return valid


def full_dq2(p,energy,q2,*,probe_pdg:int,hit_pdg:int,initial_mass=None,
             final_mass=None,lepton_mass=None,elastic_model='BBA07',axial_model='Dipole',
             kmax=4,q4_limit=True,gf=FERMI_CONSTANT,pion_mass=CHARGED_PION_MASS,q2_min=NATIVE_Q2_MIN,form_factors=None):
    """Native full COM contraction transformed to dσ/dQ², in GeV^-4.

    This is a distinct named density from the historical LS Q² formula. The
    native COM delta-function factor reduces to p_star*E_l*E_N/sqrt(s), and
    integrating azimuth and dividing by |dQ²/dcos(theta_star)| gives this factor.
    """
    if form_factors is None and set(p)!=set(cc_parameter_keys(elastic_model,axial_model,kmax)):raise ValueError('CC parameter set must contain exactly its active dependencies')
    mi,mf,ml=_masses(probe_pdg,hit_pdg,initial_mass,final_mass,lepton_mass)
    energy,q2=map(jnp.asarray,(energy,q2))
    low,high,above=weak_q2_limits(energy,mi,mf,ml,q2_min=q2_min)
    support=above&(q2>=low)&(q2<=high)&(q2>0)
    # Inactive points must not feed Q²=0 into the BBA07 sqrt coordinate:
    # its transfer derivative is singular there even though the rate is an
    # exact zero throughout this open forbidden domain.
    safe_q2=jnp.where(support,q2,1.)
    lh=_contraction(p,energy,safe_q2,mi,mf,ml,probe_pdg=probe_pdg,elastic_model=elastic_model,
        axial_model=axial_model,kmax=kmax,q4_limit=q4_limit,pion_mass=pion_mass,form_factors=form_factors)
    value=gf**2*jnp.cos(p['CabibboAngle'])**2/(8*jnp.pi*mi**2*energy**2)*lh*p['QEL-CC-XSecScale']
    valid=_valid(p,energy,mi,mf,ml,q2_min,gf,pion_mass,elastic_model,form_factors)&jnp.isfinite(q2)&(q2>=0)
    return jnp.where(valid,jnp.where(support,value,0.),jnp.nan)


def com_differential(p,energy,cosine,*,probe_pdg:int,hit_pdg:int,initial_mass=None,
                     final_mass=None,lepton_mass=None,**options):
    """dσ/(dcos(theta_star) dphi_star), GeV^-2 per free nucleon.

    Azimuth is exactly independent for a stationary unpolarized target. The
    cosine refers to the outgoing lepton and COM boost direction, as in GENIE.
    """
    mi,mf,ml=_masses(probe_pdg,hit_pdg,initial_mass,final_mass,lepton_mass)
    energy,cosine=map(jnp.asarray,(energy,cosine))
    kine=com_kinematics(energy,cosine,mi,mf,ml)
    # Negative Q² is a forbidden portion of an otherwise valid COM-angle
    # request, hence physical zero rather than malformed transfer input.
    q=jnp.maximum(kine.q2,0.)
    density=full_dq2(p,energy,q,probe_pdg=probe_pdg,hit_pdg=hit_pdg,
                     initial_mass=mi,final_mass=mf,lepton_mass=ml,**options)
    valid=jnp.isfinite(cosine)&(cosine>=-1)&(cosine<=1)
    return jnp.where(valid,density*kine.abs_dq2_dcosine/(2*jnp.pi),jnp.nan)


def com_total(p,energy,*,probe_pdg:int,hit_pdg:int,order=64,
              coordinate='log_q2',q2_lower=None,q2_upper=None,**options):
    """Integral of the native free COM measure, in GeV^-2.

    A log-Q² quadrature is an exact change of variables after the analytic
    azimuth integral. ``linear_cosine`` independently integrates the COM-angle
    density with its cut-clipped moving bounds. All bounds stay inside AD.
    """
    if order<2:raise ValueError('Quadrature order must be >=2')
    if coordinate not in ('log_q2','linear_cosine'):raise ValueError('Unsupported integration coordinate')
    mi,mf,ml=_masses(probe_pdg,hit_pdg,options.get('initial_mass'),options.get('final_mass'),options.get('lepton_mass'))
    low,high,above=weak_q2_limits(energy,mi,mf,ml,q2_min=options.get('q2_min',NATIVE_Q2_MIN))
    if q2_lower is not None:low=jnp.maximum(low,q2_lower)
    if q2_upper is not None:high=jnp.minimum(high,q2_upper)
    width=jnp.where(above,jnp.maximum(high-low,0.),0.)
    x,w=map(jnp.asarray,np.polynomial.legendre.leggauss(order))
    def panel(coordinate_lower, width, coordinate_upper):
        if coordinate=='log_q2':
            safe_low=jnp.where(coordinate_lower>0,coordinate_lower,1.);span=jnp.log1p(width/safe_low)
            q=safe_low*jnp.exp(.5*span*(x+1));weights=.5*span*w*q
            return jnp.dot(weights,full_dq2(p,energy,q,probe_pdg=probe_pdg,hit_pdg=hit_pdg,**options))
        kine=com_kinematics(energy,0.,mi,mf,ml);slope=kine.abs_dq2_dcosine
        safe_slope=jnp.where(slope>0,slope,1.)
        cmin=(kine.q2-coordinate_upper)/safe_slope;span=width/safe_slope
        cs=cmin+.5*span*(x+1)
        cs=jnp.where(width>0,cs,0.)
        return jnp.pi*span*jnp.dot(w,com_differential(p,energy,cs,probe_pdg=probe_pdg,hit_pdg=hit_pdg,**options))
    pieces=transfer_panels(p,low,width,options.get('form_factors'))
    value=panel(low,width,high) if pieces is None else jnp.sum(jax.vmap(
        lambda left, span: panel(left, span, left+span))(*pieces))
    valid=_valid(p,energy,mi,mf,ml,options.get('q2_min',NATIVE_Q2_MIN),options.get('gf',FERMI_CONSTANT),options.get('pion_mass',CHARGED_PION_MASS),options.get('elastic_model','BBA07'),options.get('form_factors'))
    if coordinate=='log_q2':valid=valid&(low>0)
    if q2_lower is not None:valid=valid&jnp.isfinite(q2_lower)
    if q2_upper is not None:valid=valid&jnp.isfinite(q2_upper)
    if q2_lower is not None and q2_upper is not None:valid=valid&(q2_lower<=q2_upper)
    return jnp.where(valid,jnp.where(width>0,value,0.),jnp.nan)
