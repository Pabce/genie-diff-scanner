"""Developing fixed-state Nieves CC density, RPA=false and Coulomb=false.

Uses the native QELUtils binding/COM coordinate and the six retained Nieves
tensor entries. This is not a nuclear average or an event proposal. The first
profile has no QvalueShifter child and uses BBA07/Dipole form factors.
"""
import jax.numpy as jnp
from . import free_weak as w, nuclear_qel_com as com, nuclear_nieves_tensor as tensor
from .free_weak_com import _positive_sqrt
from ..core.contracts import Prediction, Status, Measure

MEASURE=Measure(('cos_theta_star','phi_star'),'GeV^-2','per_nucleus',
    support_description='Fixed-state Nieves CC kPSQELEvGen, RPA=false/Coulomb=false; no averaging')
NATIVE_SMALL=1e-6


def rotate_to_transfer(vector,transfer):
    """Native shortest rotation taking transfer to +z, energy-last input.

    Exactly antipodal transfer uses the native +y rotation axis. Degenerate
    rotation coordinates have no ordinary derivative claim in this profile.
    """
    vector=jnp.asarray(vector);q=jnp.asarray(transfer)
    transverse2=q[0]*q[0]+q[1]*q[1];magnitude2=jnp.dot(q,q)
    transverse=_positive_sqrt(transverse2);magnitude=_positive_sqrt(magnitude2)
    axis=jnp.array([q[1],-q[0],0.])/jnp.where(transverse>0,transverse,1.)
    cosine=q[2]/jnp.where(magnitude>0,magnitude,1.)
    sine=transverse/jnp.where(magnitude>0,magnitude,1.)
    v=vector[:3]
    rotated=v*cosine+jnp.cross(axis,v)*sine+axis*jnp.dot(axis,v)*(1-cosine)
    special=jnp.where(q[2]<0,jnp.array([-v[0],v[1],-v[2]]),v)
    return jnp.concatenate((jnp.where(transverse2>0,rotated,special),vector[3:]))


def differential(parameters,state,spec,energy,cosine,phi,*,
                 lindhard_kf_initial,lindhard_kf_final,
                 initial_mass=None,final_mass=None,lepton_mass=None,
                 gf=w.FERMI_CONSTANT,pion_mass=w.CHARGED_PION_MASS,
                 q2_min=w.NATIVE_Q2_MIN):
    """Raw fixed-state dσ/dcosθ* dφ*, no RPA/Coulomb/QvalueShifter.

    The Lindhard Fermi momenta are the actual initial/final species values
    resolved by Nieves' empty-target nuclear-model selector. They are separate
    from both the binding service and PauliBlocker inputs. The native helper
    swaps this ordered pair again for antineutrinos; that behavior is retained.
    OnShell binding sets the native assume-free bit, disabling both nuclear
    support vetoes and Pauli blocking while retaining the species count.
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
    if not on_shell:
        first=jnp.asarray(lindhard_kf_initial);second=jnp.asarray(lindhard_kf_final)
        valid=valid&jnp.isfinite(first)&(first>=0)&jnp.isfinite(second)&(second>=0)
        imaginary=tensor.imaginary_lindhard(jnp.where(support,q0,0.),jnp.where(support,dq,1.),
            first,second,mass,is_neutrino=spec.probe_pdg>0)
        support=support&(imaginary.imaginary<=NATIVE_SMALL)
    # Valid harmless inactive arguments preserve zero derivatives in open
    # forbidden domains without changing any accepted physical state.
    q0safe=jnp.where(support,q0,0.);dqsafe=jnp.where(support,dq,1.)
    q2safe=jnp.where(support,q2tilde,1.)
    ff=w.ls_cc_form_factors(parameters,q2safe,mi,pion_mass=pion_mass)
    qt=jnp.where(support,transfer,jnp.array([0.,0.,1.]))
    energy_first=lambda v:jnp.concatenate((v[3:],v[:3]))
    rot=[energy_first(rotate_to_transfer(v,qt)) for v in (probe,ni,k.lepton)]
    contraction=tensor.contraction(*rot,q0safe,dqsafe,mass,ff,probe_sign=1 if spec.probe_pdg>0 else -1)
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
