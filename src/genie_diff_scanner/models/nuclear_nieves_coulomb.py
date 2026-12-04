"""Fixed-state Nieves Coulomb/Qvalue composition on the local-density branch.

The explicit-potential entry point can consume the native default vcr result.
The composed entry point uses a separately chosen pure potential quadrature.
These numerical profiles are distinct; neither is a nuclear-state average.
"""
import jax
import jax.numpy as jnp
from . import free_weak as w,nuclear_qel_com as com,nuclear_general as nuclear
from . import nuclear_nieves_tensor as tensor,nuclear_nieves_rpa as rpa
from . import nuclear_coulomb as coulomb
from .mec_controls import qvalue_shift_key
from .nuclear_nieves import rotate_to_transfer,NATIVE_SMALL
from .free_weak_com import _positive_sqrt
from ..core.contracts import Prediction,Status,Measure

MEASURE=Measure(('cos_theta_star','phi_star'),'GeV^-2','per_nucleus',
    support_description='Fixed-state Nieves CC kPSQELEvGen, actual empty-target LocalFGM, Coulomb=true, explicit RPA selector and Qvalue shift; no averaging')


def differential_at_potential(parameters,state,spec,energy,cosine,phi,*,
                 potential,radius,relative_q_shift=0.,do_rpa=True,
                 hbarc=.19732698040000002,
                 initial_mass=None,final_mass=None,lepton_mass=None,
                 gf=w.FERMI_CONSTANT,pion_mass=w.CHARGED_PION_MASS,
                 q2_min=w.NATIVE_Q2_MIN):
    """Raw dσ/dcosθ* dφ* at an explicit potential and relative q0 shift.

    ``potential`` is in GeV and may be signed or zero. Coulomb remains active
    for OnShell binding; that selector only disables RPA, Lindhard and Pauli.
    The physical lepton four-vector enters the tensor unchanged; its locally
    corrected magnitude only constructs the effective transfer direction.
    All ordinary derivatives remain UNQUALIFIED, including boundary ties.
    """
    if not isinstance(do_rpa,bool):raise TypeError('RPA is an explicit static bool')
    if not isinstance(spec,com.Spec):raise TypeError('Explicit native QEL binding/target specification required')
    if set(parameters)!=set(w.cc_parameter_keys()):raise ValueError('Complete BBA07/Dipole CC parameter tree required')
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    k=com.kinematics(state,spec,energy,cosine,phi,initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=q2_min)
    on_shell=spec.binding_mode=='OnShell'
    probe=jnp.array([0.,0.,energy,energy])
    ni=k.hit.at[3].set(jnp.sqrt(mi*mi+jnp.dot(k.hit[:3],k.hit[:3])))
    potential=jnp.asarray(potential);relative_q_shift=jnp.asarray(relative_q_shift)
    if potential.ndim or relative_q_shift.ndim:raise ValueError('Scalar potential and relative Qvalue shift required')
    pl=_positive_sqrt(jnp.dot(k.lepton[:3],k.lepton[:3]));el=k.lepton[3]
    el_local=el-(1 if spec.probe_pdg>0 else -1)*potential
    coulomb_support=(el_local-ml>0)&(el-ml>jnp.abs(potential))
    # No inactive zero-momentum division, nor a square-root singularity from
    # an already rejected Coulomb threshold, is allowed to contaminate AD.
    pl_local=_positive_sqrt(jnp.where(coulomb_support,el_local*el_local-ml*ml,1.))
    local_scale=pl_local/jnp.where(coulomb_support,pl,1.)
    transfer=probe[:3]-local_scale*k.lepton[:3];dq=_positive_sqrt(jnp.dot(transfer,transfer))
    coulomb_factor=pl_local*el_local/jnp.where(coulomb_support,pl*el,1.)
    q0=k.recoil[3]-ni[3];q0=q0+q0*relative_q_shift
    q2tilde=dq*dq-q0*q0
    pauli=(jnp.linalg.norm(k.recoil[:3])>=state.pauli_kf) if spec.do_pauli and not on_shell else jnp.asarray(True)
    support=coulomb_support&k.above_threshold&(k.q2>=k.q2_low)&(k.q2<=k.q2_high)&(q2tilde>NATIVE_SMALL)&pauli
    if not on_shell:support=support&(q0>0)
    valid=w._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)&k.bound.valid
    valid=valid&jnp.isfinite(pion_mass)&(pion_mass>0)&(parameters['QEL-CC-XSecScale']>=0)&(parameters['AnomMagnMoment-P']!=0)
    valid=valid&jnp.isfinite(potential)&jnp.isfinite(relative_q_shift)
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
            if do_rpa:
                pol=rpa.polarization(q0,dq,density,central,first,second,mass,
                    hbarc=safe_hbarc,pion_mass=pion_mass,is_neutrino=spec.probe_pdg>0)
                return pol.coefficients,pol.imaginary,pol.valid
            pol=tensor.imaginary_lindhard(q0,dq,first,second,mass,is_neutrino=spec.probe_pdg>0)
            return jnp.ones(3),pol.imaginary,pol.valid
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
    raw=raw*coulomb_factor*contraction.value*k.pstar/k.sqrt_s*parameters['QEL-CC-XSecScale']*spec.target.count
    valid=valid&(~support|(contraction.valid&jnp.isfinite(raw)))
    value=jnp.where(valid,jnp.where(support,raw,0.),jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value<0,Status.UNQUALIFIED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(valid,Status.UNQUALIFIED,Status.INVALID_INPUT)
    return Prediction(jnp.atleast_1d(value),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))


def differential(parameters,state,spec,energy,cosine,phi,*,radius,
                 coulomb_parameters,rule,mode='VertexGenerator',
                 qvalue_parameters=None,do_rpa=True,**kwargs):
    """Compose the live fixed-rule potential with the fixed-state density.

    Optional Qvalue parameters use exact target/default static selection, with
    the selected value live. Absence means no shifter child. The raw potential
    error is unknown, so this wrapper does not promote convergence or gradients.
    The native default vcr numerical profile is available separately through
    ``differential_at_potential`` and must not be relabelled as this rule.
    """
    target=spec.target
    if qvalue_parameters is None:shift=0.
    else:
        if 'QvalueShiftDefault' not in qvalue_parameters:raise ValueError('QvalueShifter requires its default')
        ion=1000000000+10000*target.z+10*target.a
        shift=qvalue_parameters[qvalue_shift_key(qvalue_parameters,ion)]
    vc=coulomb.potential(coulomb_parameters,target,radius,rule,mode=mode)
    if vc.values.shape!=(1,):raise ValueError('Fixed-state density requires a scalar radius')
    result=differential_at_potential(parameters,state,spec,energy,cosine,phi,
        radius=radius,potential=vc.values[0],relative_q_shift=shift,do_rpa=do_rpa,
        hbarc=coulomb_parameters.hbarc,**kwargs)
    invalid=vc.value_status==Status.INVALID_INPUT
    status=jnp.where(invalid,Status.INVALID_INPUT,result.value_status)
    gradient=jnp.where(invalid,Status.INVALID_INPUT,jnp.where(
        (vc.gradient_status==Status.UNDEFINED_DERIVATIVE)&(status!=Status.INVALID_INPUT),
        Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    return Prediction(jnp.where(invalid,jnp.nan,result.values),status,gradient,
                      jnp.full_like(result.values,jnp.nan))
