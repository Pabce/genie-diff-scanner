"""Developing defined bound-nucleus Nieves averaged-tensor composition.

GENIE PrintDebugData=true changes the tensor to Lindhard moments. The native
free/OnShell branch leaves those moments uninitialized and is rejected.
Ordinary-provider geometry and prefactors are preserved in this separate API.
"""
import jax
import jax.numpy as jnp
from . import free_weak as w,nuclear_qel_com as com,nuclear_general as nuclear
from . import nuclear_nieves_tensor as tensor,nuclear_nieves_rpa as rpa,nuclear_nieves_fermi as fermi
from . import nuclear_nieves_averaged as averaged
from .nuclear_nieves import rotate_to_transfer,NATIVE_SMALL
from .nuclear_nieves_provider import _amplitude,_require_parameters
from .free_weak_com import _positive_sqrt
from ..core.contracts import Prediction,Status,Measure

MEASURE=Measure(('cos_theta_star','phi_star'),'GeV^-2','per_nucleus',
    support_description='Fixed-state Nieves CC kPSQELEvGen with native averaged-tensor selector, actual provider and Coulomb/RPA/Qvalue controls; no initial-state integration')


def differential_at_potential(parameters,state,spec,energy,cosine,phi,*,
                 potential,radius,relative_q_shift=0.,do_rpa=True,
                 do_coulomb=True,local_branch=True,table=None,
                 hbarc=.19732698040000002,
                 initial_mass=None,final_mass=None,lepton_mass=None,
                 gf=w.FERMI_CONSTANT,pion_mass=w.CHARGED_PION_MASS,
                 q2_min=w.NATIVE_Q2_MIN, elastic_model='BBA07',
                 axial_model='Dipole', kmax=4, q4_limit=True,
                 elastic_options=None, axial_options=None,
                 enhancement_parameters=None, enhancement_selection=None, form_factors=None):
    """Raw dσ/dcosθ* dφ* at an explicit potential and relative q0 shift.

    ``potential`` is in GeV and active only when do_coulomb=True.
    The actual empty-target ModelType selects local or table Lindhard inputs.
    Table selection is static; selected cells remain live. Native free/OnShell
    debug tensors are undefined and rejected before numerical evaluation.
    The physical lepton four-vector enters the tensor unchanged; its locally
    corrected magnitude only constructs the effective transfer direction.
    Ordinary derivatives remain UNQUALIFIED. Active medium ties are undefined.
    """
    if not all(isinstance(v,bool) for v in (do_rpa,do_coulomb,local_branch)):
        raise TypeError('RPA, Coulomb and empty-target branch are explicit static bools')
    if not isinstance(spec,com.Spec):raise TypeError('Explicit native QEL binding/target specification required')
    if spec.binding_mode=='OnShell':raise NotImplementedError('Native free/OnShell averaged moments are uninitialized')
    if spec.target.a<2:raise NotImplementedError('An explicit bound nucleus is required')
    _require_parameters(parameters,elastic_model,axial_model,kmax,elastic_options,
                        axial_options,form_factors)
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    k=com.kinematics(state,spec,energy,cosine,phi,initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=q2_min)
    on_shell=spec.binding_mode=='OnShell'
    probe=jnp.array([0.,0.,energy,energy])
    ni=k.hit.at[3].set(jnp.sqrt(mi*mi+jnp.dot(k.hit[:3],k.hit[:3])))
    potential=jnp.asarray(potential);relative_q_shift=jnp.asarray(relative_q_shift)
    if potential.ndim or relative_q_shift.ndim:raise ValueError('Scalar potential and relative Qvalue shift required')
    if do_coulomb:
        pl=_positive_sqrt(jnp.dot(k.lepton[:3],k.lepton[:3]));el=k.lepton[3]
        el_local=el-(1 if spec.probe_pdg>0 else -1)*potential
        coulomb_support=(el_local-ml>0)&(el-ml>jnp.abs(potential))
        pl_local=_positive_sqrt(jnp.where(coulomb_support,el_local*el_local-ml*ml,1.))
        local_scale=pl_local/jnp.where(coulomb_support,pl,1.)
        transfer=probe[:3]-local_scale*k.lepton[:3]
        coulomb_factor=pl_local*el_local/jnp.where(coulomb_support,pl*el,1.)
    else:
        coulomb_support=jnp.asarray(True);coulomb_factor=jnp.asarray(1.)
        transfer=probe[:3]-k.lepton[:3]
    dq=_positive_sqrt(jnp.dot(transfer,transfer))
    q0=k.recoil[3]-ni[3];q0=q0+q0*relative_q_shift
    q2tilde=dq*dq-q0*q0
    pauli=(jnp.linalg.norm(k.recoil[:3])>=state.pauli_kf) if spec.do_pauli and not on_shell else jnp.asarray(True)
    support=coulomb_support&k.above_threshold&(k.q2>=k.q2_low)&(k.q2<=k.q2_high)&(q2tilde>NATIVE_SMALL)&pauli
    if not on_shell:support=support&(q0>0)
    valid=w._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)&k.bound.valid
    valid=valid&jnp.isfinite(pion_mass)&(pion_mass>0)&(parameters['QEL-CC-XSecScale']>=0)
    if form_factors is None and elastic_model=='BBA07':
        valid=valid&(parameters['AnomMagnMoment-P']!=0)
    valid=valid&jnp.isfinite(relative_q_shift)
    if do_coulomb:valid=valid&jnp.isfinite(potential)
    valid=valid&jnp.isfinite(cosine)&(cosine>=-1)&(cosine<=1)&jnp.isfinite(phi)
    if spec.do_pauli and not on_shell:valid=valid&jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    mass=(mi+mf)/2
    coefficients=jnp.ones(3);t0=jnp.asarray(mass);r00=jnp.asarray(mass*mass)
    medium_tie=jnp.asarray(False)
    if not on_shell:
        radius=jnp.asarray(radius);hbarc=jnp.asarray(hbarc)
        if radius.ndim or hbarc.ndim:raise ValueError('Scalar radius and hbarc required')
        valid=valid&jnp.isfinite(radius)&(radius>=0)&jnp.isfinite(hbarc)&(hbarc>0)
        safe_radius=jnp.where(valid,radius,1.3);safe_hbarc=jnp.where(valid,hbarc,.19732698040000002)
        inputs=fermi.resolve(spec.target,safe_radius,local_branch=local_branch,
                             hbarc=safe_hbarc,table=table)
        density,central,first,second=inputs[:4]
        valid=valid&inputs.valid
        def calculate(_):
            if do_rpa:
                pol=rpa.polarization(q0,dq,density,central,first,second,mass,
                    hbarc=safe_hbarc,pion_mass=pion_mass,is_neutrino=spec.probe_pdg>0)
                return pol.coefficients,pol.imaginary,pol.t0,pol.r00,pol.valid,pol.tie & (pol.imaginary < 0)
            pol=tensor.imaginary_lindhard(q0,dq,first,second,mass,is_neutrino=spec.probe_pdg>0)
            return jnp.ones(3),pol.imaginary,pol.t0,pol.r00,pol.valid,pol.tie
        coefficients,imaginary,t0,r00,regular,medium_tie=jax.lax.cond(support&valid,calculate,
            lambda _:(jnp.ones(3),jnp.asarray(0.),jnp.asarray(mass),jnp.asarray(mass*mass),jnp.asarray(True),jnp.asarray(False)),None)
        valid=valid&regular
        support=support&(imaginary<=NATIVE_SMALL)
    # Valid harmless inactive arguments preserve zero derivatives in open
    # forbidden domains without changing any accepted physical state.
    q0safe=jnp.where(support,q0,0.);dqsafe=jnp.where(support,dq,1.)
    q2safe=jnp.where(support,q2tilde,1.)
    ff,ff_tie = _amplitude(parameters,q2safe,mi,energy,spec.target,pion_mass,
        form_factors=form_factors,elastic_model=elastic_model,axial_model=axial_model,
        kmax=kmax,q4_limit=q4_limit,elastic_options=elastic_options,axial_options=axial_options,
        enhancement_parameters=enhancement_parameters,enhancement_selection=enhancement_selection)
    qt=jnp.where(support,transfer,jnp.array([0.,0.,1.]))
    energy_first=lambda v:jnp.concatenate((v[3:],v[:3]))
    rot=[energy_first(rotate_to_transfer(v,qt)) for v in (probe,ni,k.lepton)]
    contraction=averaged.contraction(rot[0],rot[2],q0safe,dqsafe,mass,ff,t0,r00,probe_sign=1 if spec.probe_pdg>0 else -1,polarization=coefficients)
    # Native Gfactor includes /4. Its energy-delta factor is exactly
    # pstar*E_lepton*E_recoil/sqrt(s), canceling those two denominator energies.
    raw=gf*gf*jnp.cos(parameters['CabibboAngle'])**2/(32*jnp.pi**2*ni[3]*energy)
    raw=raw*coulomb_factor*contraction.value*k.pstar/k.sqrt_s*parameters['QEL-CC-XSecScale']*spec.target.count
    valid=valid&(~support|(contraction.valid&jnp.isfinite(raw)))
    value=jnp.where(valid,jnp.where(support,raw,0.),jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value<0,Status.UNQUALIFIED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(valid,jnp.where(support & (medium_tie|ff_tie),Status.UNDEFINED_DERIVATIVE,
        Status.UNQUALIFIED),Status.INVALID_INPUT)
    return Prediction(jnp.atleast_1d(value),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
