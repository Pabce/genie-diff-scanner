"""Developing fixed-state Nieves RPA density on the actual local-density branch.

Coulomb and QvalueShifter remain absent. This composes native binding/COM,
polarization and tensor dependencies without altering their sealed siblings.
Raw values and derivatives need independent numerical qualification.
"""
import jax
import jax.numpy as jnp
from . import free_weak as w,nuclear_qel_com as com,nuclear_general as nuclear
from . import nuclear_nieves_tensor as tensor,nuclear_nieves_rpa as rpa
from .nuclear_nieves import rotate_to_transfer,NATIVE_SMALL
from .free_weak_com import _positive_sqrt
from ..core.contracts import Prediction,Status,Measure

MEASURE=Measure(('cos_theta_star','phi_star'),'GeV^-2','per_nucleus',
    support_description='Fixed-state Nieves CC kPSQELEvGen, actual empty-target LocalFGM, RPA=true/Coulomb=false; no averaging')


def differential(parameters,state,spec,energy,cosine,phi,*,
                 radius,hbarc=.19732698040000002,
                 initial_mass=None,final_mass=None,lepton_mass=None,
                 gf=w.FERMI_CONSTANT,pion_mass=w.CHARGED_PION_MASS,
                 q2_min=w.NATIVE_Q2_MIN):
    """Raw RPA=true/Coulomb=false density for the actual empty-target LFG branch.

    Radius feeds native A*rho and ordered species kF. Binding and Pauli state
    inputs remain separate; no nuclear-state average is performed. OnShell
    binding disables RPA and the Lindhard veto exactly as the native assume-free
    bit does. Table-based empty-target branches and QvalueShifter are unsupported.
    """
    if not isinstance(spec,com.Spec):raise TypeError('Explicit native QEL binding/target specification required')
    if set(parameters)!=set(w.cc_parameter_keys()):raise ValueError('Complete BBA07/Dipole CC parameter tree required')
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    k=com.kinematics(state,spec,energy,cosine,phi,initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=q2_min)
    on_shell=spec.binding_mode=='OnShell'
    probe=jnp.array([0.,0.,energy,energy])
    ni=k.hit.at[3].set(jnp.sqrt(mi*mi+jnp.dot(k.hit[:3],k.hit[:3])))
    transfer=probe[:3]-k.lepton[:3];dq=_positive_sqrt(jnp.dot(transfer,transfer))
    q0=k.recoil[3]-ni[3];q2tilde=dq*dq-q0*q0
    pauli=(jnp.linalg.norm(k.recoil[:3])>=state.pauli_kf) if spec.do_pauli and not on_shell else jnp.asarray(True)
    support=k.above_threshold&(k.q2>=k.q2_low)&(k.q2<=k.q2_high)&(q2tilde>NATIVE_SMALL)&pauli
    if not on_shell:support=support&(q0>0)
    valid=w._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)&k.bound.valid
    valid=valid&jnp.isfinite(pion_mass)&(pion_mass>0)&(parameters['QEL-CC-XSecScale']>=0)&(parameters['AnomMagnMoment-P']!=0)
    valid=valid&jnp.isfinite(cosine)&(cosine>=-1)&(cosine<=1)&jnp.isfinite(phi)
    if spec.do_pauli and not on_shell:valid=valid&jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    mass=(mi+mf)/2
    coefficients=jnp.ones(3)
    if not on_shell:
        radius=jnp.asarray(radius);hbarc=jnp.asarray(hbarc)
        if radius.ndim or hbarc.ndim:raise ValueError('Scalar radius and hbarc required')
        valid=valid&jnp.isfinite(radius)&(radius>=0)&jnp.isfinite(hbarc)&(hbarc>0)
        safe_radius=jnp.where(valid,radius,1.3);safe_hbarc=jnp.where(valid,hbarc,.19732698040000002)
        target=spec.target;other=nuclear.Target(target.a,target.z,not target.neutron)
        density=target.a*nuclear.density(safe_radius,target)
        central=target.a*nuclear.density(0.,target)
        first=nuclear.local_fermi_momentum(safe_radius,target,hbarc=safe_hbarc)
        second=nuclear.local_fermi_momentum(safe_radius,other,hbarc=safe_hbarc)
        def calculate(_):
            pol=rpa.polarization(q0,dq,density,central,first,second,mass,
                hbarc=safe_hbarc,pion_mass=pion_mass,is_neutrino=spec.probe_pdg>0)
            return pol.coefficients,pol.imaginary,pol.valid
        coefficients,imaginary,regular=jax.lax.cond(support&valid,calculate,
            lambda _:(jnp.ones(3),jnp.asarray(0.),jnp.asarray(True)),None)
        valid=valid&regular
        support=support&(imaginary<=NATIVE_SMALL)
    # Valid harmless inactive arguments preserve zero derivatives in open
    # forbidden domains without changing any accepted physical state.
    q0safe=jnp.where(support,q0,0.);dqsafe=jnp.where(support,dq,1.)
    q2safe=jnp.where(support,q2tilde,1.)
    ff=w.ls_cc_form_factors(parameters,q2safe,mi,pion_mass=pion_mass)
    qt=jnp.where(support,transfer,jnp.array([0.,0.,1.]))
    energy_first=lambda v:jnp.concatenate((v[3:],v[:3]))
    rot=[energy_first(rotate_to_transfer(v,qt)) for v in (probe,ni,k.lepton)]
    contraction=tensor.contraction(*rot,q0safe,dqsafe,mass,ff,probe_sign=1 if spec.probe_pdg>0 else -1,polarization=coefficients)
    # Native Gfactor includes /4. Its energy-delta factor is exactly
    # pstar*E_lepton*E_recoil/sqrt(s), canceling those two denominator energies.
    raw=gf*gf*jnp.cos(parameters['CabibboAngle'])**2/(32*jnp.pi**2*ni[3]*energy)
    raw=raw*contraction.value*k.pstar/k.sqrt_s*parameters['QEL-CC-XSecScale']*spec.target.count
    valid=valid&(~support|(contraction.valid&jnp.isfinite(raw)))
    value=jnp.where(valid,jnp.where(support,raw,0.),jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value<0,Status.UNQUALIFIED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(valid,Status.UNQUALIFIED,Status.INVALID_INPUT)
    return Prediction(jnp.atleast_1d(value),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
