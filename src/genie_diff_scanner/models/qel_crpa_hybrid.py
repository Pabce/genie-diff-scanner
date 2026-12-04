"""Raw CRPA/HF/PW and SuSA-blend nuclear QE profiles from explicit tensors.

Native q0 chooses low/medium/high before removal-energy translation. Reference
C12/O16/Ar40 tensors are per atom; their active-species division precedes target
multiplicity and kF scaling. Hybrid branch and XML blend parameters remain live.
No arbitrary point, derivative, integral or named-tune qualification is implied.
"""
from dataclasses import dataclass
from typing import NamedTuple
import math
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import read_tensor
from genie_diff_scanner.core.contracts import Status
from . import qel_susav2_general as susa
from .nuclear_general import Target,table_fermi_momentum
from .mec_controls import qvalue_shift_key
from .tensor_weak import kinematics,rosenbluth_contraction

CONFIGS={'CRPA':2,'HF':3,'CRPASuSAv2Hybrid':4,'HFSuSAv2Hybrid':5,
         'CRPAPW':6,'HFPW':7,'CRPAPWSuSAv2Hybrid':8,'HFPWSuSAv2Hybrid':9,'SuSAv2Blend':10}


def reference_target(target):
    """Native exact Ar40 exception precedes the generic A>=22 O16 route."""
    if target.a<15:return Target(12,6)
    if target.a==40 and target.z==18:return Target(40,18)
    return Target(16,8)


@dataclass(frozen=True)
class Profile:
    target:Target
    probe:int
    hit:int
    model:str
    table_name:str='SuSA'
    kf_target_pdg:int=1000060120
    kf_reference_pdg:int=1000060120
    blend_mode:int=2
    qvalue_shifter:bool=False
    reference_q_value:float|None=None

    def __post_init__(self):
        if self.target.a<2:raise ValueError('Complex nuclear target required')
        if self.model not in CONFIGS:raise ValueError('Explicit supported CRPA/HF/PW/blend model required')
        if self.probe not in (12,-12,14,-14,16,-16):raise NotImplementedError('Native non-SuSA EM tensor routes remain missing; weak CC only')
        if self.hit!=(2112 if self.probe>0 else 2212):raise ValueError('Weak CC hit species mismatch')
        if self.hybrid and self.blend_mode not in (1,2):raise NotImplementedError('Explicit native linear or exponential hybrid profile required')
        if self.qvalue_shifter and (self.reference_q_value is None or not math.isfinite(self.reference_q_value)):raise ValueError('Exported reference-target Q value required')

    @property
    def reference(self):return reference_target(self.target)
    @property
    def hybrid(self):return CONFIGS[self.model] in (4,5,8,9)
    @property
    def needs_microscopic(self):return self.model!='SuSAv2Blend'
    @property
    def needs_blend(self):return self.hybrid or self.model=='SuSAv2Blend'
    @property
    def family(self):return self.model.replace('SuSAv2Hybrid','')
    @property
    def blend_kind(self):return 'QE_SuSABlend_anu' if self.probe<0 and self.target.a==40 and self.target.z==18 else 'QE_SuSABlend'


class Tensors(NamedTuple):
    low:object=None
    medium:object=None
    high:object=None
    blend:object=None


def profile_from_table(target,probe,hit,model,table,*,table_name='SuSA',**options):
    ref=reference_target(target);_,rp=table_fermi_momentum(table,Target(ref.a,ref.z));_,tp=table_fermi_momentum(table,Target(target.a,target.z))
    profile=Profile(target,probe,hit,model,table_name,tp,rp,**options)
    parameters={}
    if target.pdg!=ref.pdg:
        rv,_=table_fermi_momentum(table,Target(ref.a,ref.z));tv,_=table_fermi_momentum(table,Target(target.a,target.z))
        parameters={susa.kf_key(table_name,rp):rv,susa.kf_key(table_name,tp):tv}
    return profile,parameters


def parameter_keys(profile,parameters):
    keys={'CKM-Vud','QEL-CC-XSecScale',susa.removal_key(profile.target.a),susa.removal_key(profile.reference.a)}
    if profile.target.pdg!=profile.reference.pdg:keys|={susa.kf_key(profile.table_name,profile.kf_reference_pdg),susa.kf_key(profile.table_name,profile.kf_target_pdg)}
    if profile.qvalue_shifter:keys.add(qvalue_shift_key(parameters,profile.target.pdg))
    if profile.hybrid:keys|=({'q0-Blend-Start','q0-Blend-End'} if profile.blend_mode==1 else {'q-Blend-ref','q-Blend-del'})
    return keys


def tensor_keys(profile):
    keys=[]
    if profile.needs_microscopic:
        prefix='QE_'+profile.family+('_anu' if profile.probe<0 else '')
        keys.extend(prefix+'_'+suffix for suffix in ('Low','Medium','High'))
    if profile.needs_blend:keys.append(profile.blend_kind)
    return tuple(k+'@Pdg='+str(profile.reference.pdg) for k in keys)


def load_tensor(path,profile,kind,*,expected_sha256):
    """Strict original asset input; exact registry key and native header differ."""
    asset=read_tensor(path,expected_sha256=expected_sha256,policy='strict')
    if (asset.a,asset.z)!=(profile.reference.a,profile.reference.z):raise ValueError('Reference target mismatch')
    key=kind.split('@',1)[0]
    expected=key.replace('_Medium','_Mid').replace('QE_CRPAPW','QE_PW_CRPA').replace('QE_HFPW','QE_PW_HF')
    if '_anu_' in expected:expected='anu_'+expected.replace('_anu_','_')
    # Blend antineutrino headers are checked by the actual asset preflight;
    # accept only the explicit literal type supplied by its registry profile.
    if key=='QE_SuSABlend_anu':expected='anu_QE_SuSABlend'
    if asset.kind!=expected:raise ValueError('Tensor header does not match requested profile: '+asset.kind+' != '+expected)
    return asset


def energy_shift(profile,parameters):
    shift=parameters[susa.removal_key(profile.target.a)]-parameters[susa.removal_key(profile.reference.a)]
    if profile.qvalue_shifter:shift+=(profile.reference_q_value+shift)*parameters[qvalue_shift_key(parameters,profile.target.pdg)]
    return shift


def per_atom_scale(profile,parameters):
    target_count=profile.target.a-profile.target.z if profile.probe>0 else profile.target.z
    ref=profile.reference;reference_count=ref.a-ref.z if profile.probe>0 else ref.z
    factor=target_count/reference_count
    if profile.target.pdg!=ref.pdg:factor*=parameters[susa.kf_key(profile.table_name,profile.kf_reference_pdg)]/parameters[susa.kf_key(profile.table_name,profile.kf_target_pdg)]
    return factor


def blend_fraction(profile,parameters,q0,q3):
    """Native blends use unshifted guard transfer, not tensor coordinates."""
    if profile.blend_mode==1:
        start,end=parameters['q0-Blend-Start'],parameters['q0-Blend-End']
        return jnp.where(q0<start,0.,jnp.where(q0>end,1.,(q0-start)/(end-start)))
    phi=jnp.pi/2.*(1.-1./(1.+jnp.exp((q3-parameters['q-Blend-ref'])/parameters['q-Blend-del'])))
    return jnp.sin(phi)**2


def differential(tensors,profile,parameters,energy,kinetic,cosine,*,incident_mass,final_mass,
                 alpha=1/137.03599976,fermi_constant=1.16639e-5):
    """Scalar d²sigma/dTl/dcos in GeV^-3 per nucleus; raw AD unqualified.

    Signed nonzero blend widths/spans retain the literal native branch order.
    Zero widths/spans are explicitly unsupported by this regular profile."""
    if set(parameters)!=parameter_keys(profile,parameters):raise ValueError('Exactly active selected XML parameters required')
    energy,kinetic,cosine=map(jnp.asarray,(energy,kinetic,cosine))
    if any(x.ndim for x in (energy,kinetic,cosine)):raise ValueError('Scalar point required; use vmap')
    inputs=(parameters,energy,kinetic,cosine,incident_mass,final_mass,alpha,fermi_constant)
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(jnp.asarray(x))) for x in jax.tree_util.tree_leaves(inputs)]))
    valid&=(energy>incident_mass)&(incident_mass>=0)&(final_mass>=0)&(jnp.abs(cosine)<=1)&(alpha>0)&(fermi_constant>0)
    for key in parameters:
        if key.startswith('FermiMomentumTable::'):valid&=parameters[key]>0
    regular_blend=jnp.asarray(True)
    if profile.hybrid:
        regular_blend=jnp.asarray((parameters['q0-Blend-End']!=parameters['q0-Blend-Start']) if profile.blend_mode==1 else parameters['q-Blend-del']!=0)
    k=kinematics(energy,kinetic,cosine,incident_mass,final_mass);shift=energy_shift(profile,parameters)
    physical=(kinetic>0)&(kinetic+final_mass<=energy)&(k.guard_q3*k.guard_q3-k.q0*k.q0>=1e-4)
    def evaluate(micro):
        blend=tensors.blend
        if (profile.needs_microscopic and micro is None) or (profile.needs_blend and blend is None):return jnp.asarray(jnp.nan),jnp.asarray(Status.MISSING_ASSET,dtype=jnp.int64)
        lower=micro if profile.needs_microscopic else blend;upper=blend if profile.needs_blend else micro
        assets=([micro] if profile.needs_microscopic else [])+([blend] if profile.needs_blend else [])
        good=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for t in assets for x in t]))
        good&=jnp.all(jnp.stack([jnp.all(jnp.diff(axis)>0) for t in assets for axis in (t.q0,t.q3)]))
        support=physical&(k.q0-shift>=lower.q0[0])&(k.q0-shift<=upper.q0[-1])&(k.guard_q3>=lower.q3[0])&(k.guard_q3<=upper.q3[-1])
        def calculate(_):
            def contract(t):return rosenbluth_contraction(t,energy,kinetic,cosine,shift,probe=profile.probe,incident_mass=incident_mass,final_mass=final_mass,ckm_vud=parameters['CKM-Vud'],alpha=alpha,fermi_constant=fermi_constant)
            if profile.hybrid:
                fraction=blend_fraction(profile,parameters,k.q0,k.guard_q3)
                if profile.blend_mode==1:value=fraction*contract(blend)+(1.-fraction)*contract(micro)
                else:
                    # Native independently evaluates sin² and cos²; retain that
                    # source order instead of replacing cos² by1-sin².
                    phi=jnp.pi/2.*(1.-1./(1.+jnp.exp((k.guard_q3-parameters['q-Blend-ref'])/parameters['q-Blend-del'])))
                    value=fraction*contract(blend)+jnp.cos(phi)**2*contract(micro)
            else:value=contract(blend if profile.needs_blend else micro)
            return value*per_atom_scale(profile,parameters)*parameters['QEL-CC-XSecScale']
        value=jax.lax.cond(valid&regular_blend&good&support,calculate,lambda _:jnp.asarray(0.),None)
        status=jnp.where(~valid|~good,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
        return jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan),status
    if profile.needs_microscopic:
        index=jnp.where(k.q0<.060,0,jnp.where(k.q0<.150,1,2))
        branches=tuple((lambda _,tensor=t:evaluate(tensor)) for t in tensors[:3]);value,status=jax.lax.switch(index,branches,operand=None)
    else:value,status=evaluate(None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~regular_blend,Status.UNSUPPORTED,status))
    return susa._prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan),status)
