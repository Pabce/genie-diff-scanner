"""Fixed nuclear-state LS CC COM kernel for native NewQEL integration.

This slice preserves QELUtils binding/rotation/boost and the de Forest
FullDifferentialXSec contraction. It is an integrand, not a nuclear total or an
event-generator law. Native NewQEL averages every initial state, including zero
states, while event generation uses a different conditional angular proposal.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax.numpy as jnp
from . import nuclear_general as n
from . import free_weak as w
from .qel_form_factors import Evaluation
from .free_weak_com import _positive_sqrt
from ..core.contracts import Prediction,Status,Measure

MEASURE=Measure(('cos_theta_star','phi_star'),'GeV^-2','per_nucleus',support_description='Native LS CC kPSQELEvGen at a fixed initial nuclear state; no nuclear-state averaging')
BINDING_MODES=('UseNuclearModel','UseGroundStateRemnant','OnShell','ValenciaStyleQValue')

class State(NamedTuple):
    momentum: object
    removal: float
    nucleus_mass: float
    remnant_mass: float
    isobar_mass: float
    kf_initial: float
    kf_final: float
    pauli_kf: float

@dataclass(frozen=True)
class Spec:
    target: n.Target
    probe_pdg: int
    binding_mode: str='UseNuclearModel'
    do_pauli: bool=True

    def __post_init__(self):
        if abs(self.probe_pdg) not in w.LEPTON_MASSES:raise NotImplementedError('LS CC supports six neutrino/antineutrino probes')
        if self.target.neutron!=(self.probe_pdg>0):raise ValueError('CC QE hit species does not match probe sign')
        if self.binding_mode not in BINDING_MODES:raise NotImplementedError('Unknown native binding mode')

class BoundState(NamedTuple):
    energy: object
    removal: object
    valid: object

class Kinematics(NamedTuple):
    hit: object
    lepton: object
    recoil: object
    q2: object
    q2_tilde: object
    q0_tilde: object
    q2_low: object
    q2_high: object
    pstar: object
    sqrt_s: object
    above_threshold: object
    bound: BoundState


def bind(state,spec,initial_mass,*,average_nucleon_mass=(w.PROTON_MASS+w.NEUTRON_MASS)/2):
    """Native binding rule; no resampling or renormalization of invalid states."""
    momentum=jnp.asarray(state.momentum)
    if momentum.shape!=(3,):raise ValueError('One initial momentum vector with shape (3,) is required; vmap handles batches')
    p2=jnp.dot(momentum,momentum);onshell=jnp.sqrt(initial_mass**2+p2)
    valid=jnp.all(jnp.isfinite(momentum))&jnp.isfinite(initial_mass)&(initial_mass>0)
    if spec.binding_mode=='OnShell':return BoundState(onshell,jnp.asarray(0.),valid)
    mi=state.nucleus_mass;valid=valid&jnp.isfinite(mi)&(mi>0)
    if spec.binding_mode=='UseNuclearModel':
        removal=state.removal;mf=mi+removal-initial_mass;valid=valid&jnp.isfinite(removal)&(mf>0)
    elif spec.binding_mode=='UseGroundStateRemnant':
        mf=state.remnant_mass;removal=mf-mi+initial_mass;valid=valid&jnp.isfinite(mf)&(mf>0)
    else:
        q=state.isobar_mass-mi
        q_lfg=jnp.sqrt(average_nucleon_mass**2+state.kf_final**2)-jnp.sqrt(average_nucleon_mass**2+state.kf_initial**2)
        ef=mi-onshell+q-q_lfg;mf=_positive_sqrt(ef*ef-p2);removal=mf-mi+initial_mass
        valid=valid&jnp.isfinite(state.isobar_mass)&(state.isobar_mass>0)&jnp.isfinite(state.kf_initial)&(state.kf_initial>=0)&jnp.isfinite(state.kf_final)&(state.kf_final>=0)
    energy=mi-jnp.sqrt(mf*mf+p2)
    valid=valid&jnp.isfinite(energy)&(energy>0)&(energy*energy>p2)
    return BoundState(jnp.where(valid,energy,jnp.nan),jnp.where(valid,removal,jnp.nan),valid)


def dot(a,b):return a[3]*b[3]-jnp.dot(a[:3],b[:3])


def _boost(vector,energy,beta):
    b2=jnp.dot(beta,beta);gamma=1/jnp.sqrt(1-b2);bp=jnp.dot(beta,vector)
    gamma2=(gamma-1)/jnp.where(b2>0,b2,1.)
    return jnp.concatenate((vector+(gamma2*bp+gamma*energy)*beta,jnp.atleast_1d(gamma*(energy+bp))))


def kinematics(state,spec,energy,cosine,phi,*,initial_mass=None,final_mass=None,lepton_mass=None,q2_min=w.NATIVE_Q2_MIN):
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    bound=bind(state,spec,mi);p3=jnp.where(bound.valid,jnp.asarray(state.momentum),jnp.zeros(3));ei=jnp.where(bound.valid,bound.energy,mi)
    hit=jnp.concatenate((p3,jnp.atleast_1d(ei)));probe=jnp.array([0.,0.,energy,energy]);total=hit+probe;s=dot(total,total)
    above=(s>(mf+ml)**2)&bound.valid
    safe_s=jnp.where(above,s,(mf+ml+1.)**2);root=jnp.sqrt(safe_s);el=(safe_s-mf*mf+ml*ml)/(2*root);pstar=_positive_sqrt(el*el-ml*ml)
    beta=total[:3]/total[3];b2=jnp.dot(beta,beta);beta=jnp.where(b2<1,beta,jnp.zeros(3));bnorm=_positive_sqrt(jnp.dot(beta,beta));bhat=beta/jnp.where(bnorm>0,bnorm,1.)
    bx,by,bz=bhat;den=jnp.where(1+bz>0,1+bz,1.)
    ex=jnp.array([1-bx*bx/den,-bx*by/den,-bx]);ey=jnp.array([-bx*by/den,1-by*by/den,-by]);ez=bhat
    backwards=(bx==0)&(by==0)&(bz<0)
    ex=jnp.where(backwards,jnp.array([-1.,0.,0.]),ex);ey=jnp.where(backwards,jnp.array([0.,1.,0.]),ey);ez=jnp.where(bnorm>0,ez,jnp.array([0.,0.,1.]))
    sin=_positive_sqrt(1-cosine*cosine);direction=sin*jnp.cos(phi)*ex+sin*jnp.sin(phi)*ey+cosine*ez
    lepton=_boost(pstar*direction,el,beta);recoil=_boost(-pstar*direction,jnp.sqrt(pstar*pstar+mf*mf),beta)
    q=probe-lepton;onshell_hit=hit.at[3].set(jnp.sqrt(mi*mi+jnp.dot(p3,p3)));qt=recoil-onshell_hit
    offshell_mass=jnp.sqrt(jnp.maximum(ei*ei-jnp.dot(p3,p3),1e-30));rest_energy=energy*(ei-p3[2])/offshell_mass
    low,high,allowed=w.weak_q2_limits(rest_energy,offshell_mass,mf,ml,q2_min=q2_min)
    return Kinematics(hit,lepton,recoil,-dot(q,q),-dot(qt,qt),qt[3],low,high,pstar,root,above&allowed,bound)


def differential(parameters,state,spec,energy,cosine,phi,*,initial_mass=None,final_mass=None,lepton_mass=None,gf=w.FERMI_CONSTANT,pion_mass=w.CHARGED_PION_MASS,q2_min=w.NATIVE_Q2_MIN,form_factors=None):
    """Native dσ/dcosθ* dφ*, per nucleus, at one initial nuclear state.

    The default is BBA07/Dipole. A resolved provider callback receives the
    live tree, effective Q², and keyword inputs lab_energy, hit_mass, target_a.
    No state-threshold acceptance factor or event proposal factor is inserted.
    """
    if form_factors is None and set(parameters)!=set(w.cc_parameter_keys()):raise ValueError('Expected the complete BBA07/Dipole LS CC parameter tree')
    mi=(w.NEUTRON_MASS if spec.target.neutron else w.PROTON_MASS) if initial_mass is None else initial_mass
    mf=(w.PROTON_MASS if spec.target.neutron else w.NEUTRON_MASS) if final_mass is None else final_mass
    ml=w.LEPTON_MASSES[abs(spec.probe_pdg)] if lepton_mass is None else lepton_mass
    k=kinematics(state,spec,energy,cosine,phi,initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=q2_min)
    on_shell=spec.binding_mode=='OnShell'
    pauli=(jnp.linalg.norm(k.recoil[:3])>=state.pauli_kf) if spec.do_pauli and not on_shell else jnp.asarray(True)
    support=k.above_threshold&(k.q2>=k.q2_low)&(k.q2<=k.q2_high)&(k.q2_tilde>0)&pauli
    if not on_shell:support=support&(k.q0_tilde>0)
    q2=jnp.where(support,k.q2_tilde,1.)
    factors = (w.ls_cc_form_factors(parameters, q2, mi, pion_mass=pion_mass) if form_factors is None else
               form_factors(parameters, q2, lab_energy=energy, hit_mass=mi, target_a=spec.target.a))
    ff_boundary = support & factors.nonsmooth if isinstance(factors, Evaluation) else False
    if isinstance(factors, Evaluation):
        factors = factors.values
    f1,f2,fa,fp=jnp.moveaxis(factors,-1,0);mass=(mi+mf)/2;tau=q2/(4*mass*mass)
    h1=fa*fa*(1+tau)+tau*(f1+f2)**2;h2=fa*fa+f1*f1+tau*f2*f2;h3=2*fa*(f1+f2);h4=.25*f2*f2*(1-tau)+.5*f1*f2+fa*fp-tau*fp*fp
    probe=jnp.array([0.,0.,energy,energy]);ni=k.hit.at[3].set(jnp.sqrt(mi*mi+jnp.dot(k.hit[:3],k.hit[:3])));qt=k.recoil-ni;l=k.lepton
    kl=dot(probe,l);kn=dot(probe,ni);nl=dot(ni,l);kq=dot(probe,qt);lq=dot(l,qt)
    l1=2*kl*mass*mass;l2=2*kn*nl-kl*mass*mass;l3=(-1 if spec.probe_pdg>0 else 1)*(kn*lq-kq*nl);l4=kl*dot(qt,qt)-2*kq*lq;l5=kn*lq+nl*kq-kl*dot(ni,qt)
    contraction=2*(l1*h1+l2*h2+l3*h3+l4*h4+l5*h2)
    # The native delta factor is exactly pstar*E_lepton*E_recoil/sqrt(s).
    # Cancelling these energies avoids artificial division by inactive values.
    raw=gf*gf*jnp.cos(parameters['CabibboAngle'])**2/(8*jnp.pi**2*ni[3]*energy)*contraction*k.pstar/k.sqrt_s*parameters['QEL-CC-XSecScale']*spec.target.count
    valid=w._valid_inputs(parameters,energy,jnp.asarray(0.),mi,mf,ml,q2_min,gf)&k.bound.valid&jnp.isfinite(pion_mass)&(pion_mass>0)&(parameters['QEL-CC-XSecScale']>=0)
    if form_factors is None:valid=valid&(parameters['AnomMagnMoment-P']!=0)
    valid=valid&jnp.isfinite(cosine)&(cosine>=-1)&(cosine<=1)&jnp.isfinite(phi)
    if spec.do_pauli and not on_shell:valid=valid&jnp.isfinite(state.pauli_kf)&(state.pauli_kf>=0)
    valid=valid&(~support|jnp.isfinite(raw))
    value=jnp.where(valid,jnp.where(support,raw,0.),jnp.nan)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))
    boundary=(k.q2==k.q2_low)|(k.q2==k.q2_high)|(k.q2_tilde==0)|((k.q0_tilde==0)&(not on_shell))|ff_boundary
    total=k.hit+jnp.array([0.,0.,energy,energy])
    boundary=boundary|(dot(total,total)==(mf+ml)**2)|(jnp.abs(cosine)==1)
    # The native COM-axis rotation has no unique continuation at zero boost
    # or at its antipodal (-z) choice. Values retain the native chosen axes.
    boundary=boundary|((total[0]==0)&(total[1]==0)&(total[2]<=0))
    if spec.binding_mode=='ValenciaStyleQValue':
        mn=(w.PROTON_MASS+w.NEUTRON_MASS)/2
        q_lfg=jnp.sqrt(mn*mn+state.kf_final**2)-jnp.sqrt(mn*mn+state.kf_initial**2)
        ef=state.isobar_mass-ni[3]-q_lfg
        boundary=boundary|(ef*ef==jnp.dot(k.hit[:3],k.hit[:3]))
    if spec.do_pauli and not on_shell:boundary=boundary|(jnp.linalg.norm(k.recoil[:3])==state.pauli_kf)
    gradient=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(boundary,Status.UNDEFINED_DERIVATIVE,Status.OK))
    return Prediction(jnp.atleast_1d(value),jnp.atleast_1d(status),jnp.atleast_1d(gradient),jnp.full((1,),jnp.nan))
