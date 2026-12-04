"""Raw named SuSAv2 QE tensor density for explicit nuclear targets.

The reference tensor is per active nucleon. Its removal-energy translation is
Eb(target)-Eb(C12), and non-C12 scaling is kF(C12)/kF(target). These differ from
the MEC contract. CRPA/HF/blended constructions are separate unfinished profiles.
"""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import read_tensor
from genie_diff_scanner.core.contracts import Prediction, Status, Measure
from .nuclear_general import Target, table_fermi_momentum
from .tensor_weak import kinematics, rosenbluth_contraction
from .mec_controls import qvalue_shift_key

MEASURE=Measure(('Tl','costheta_l'),'GeV^-3','per_nucleus')
REMOVAL='RFG-NucRemovalE@Pdg='
CARBON=REMOVAL+'1000060120'


def removal_key(a):
    ion=(1000020040 if a<=4 else 1000030060 if a<9 else 1000060120 if a<15
         else 1000080160 if a<22 else 1000120240 if a<40 else 1000180400 if a<56
         else 1000260560 if a<119 else 1000501190 if a<206 else 1000822080)
    return REMOVAL+str(ion)


def kf_key(table_name,pdg):
    return 'FermiMomentumTable::'+table_name+'::p@Pdg='+str(pdg)


@dataclass(frozen=True)
class Profile:
    target: Target
    probe: int
    hit: int
    table_name: str='SuSA'
    kf_target_pdg: int=1000060120
    kf_reference_pdg: int=1000060120
    qvalue_shifter: bool=False
    reference_q_value: float|None=None

    def __post_init__(self):
        if self.target.a<2:raise ValueError('A complex nuclear target is required')
        if self.probe not in (11,12,-12,14,-14,16,-16):
            raise NotImplementedError('Positive electron and signed weak CC only; native other charged-lepton zero is a distinct contract')
        if self.hit not in (2212,2112):raise ValueError('Explicit hit species required')
        if self.probe!=11 and self.hit!=(2112 if self.probe>0 else 2212):raise ValueError('Weak CC requires the native hit species')
        if self.qvalue_shifter and (self.reference_q_value is None or not math.isfinite(self.reference_q_value)):
            raise ValueError('Optional shifter requires an exported reference Q value')

    @property
    def em(self):return self.probe==11
    @property
    def scale_key(self):return 'QEL-EM-XSecScale' if self.em else 'QEL-CC-XSecScale'
    @property
    def kind(self):return ('QE_EM_proton' if self.hit==2212 else 'QE_EM_neutron') if self.em else 'QE_Full'


def profile_from_table(target,probe,hit,table,*,table_name='SuSA',**options):
    ref,ref_pdg=table_fermi_momentum(table,Target(12,6));value,target_pdg=table_fermi_momentum(table,Target(target.a,target.z))
    profile=Profile(target,probe,hit,table_name,target_pdg,ref_pdg,**options)
    values={} if target.pdg==1000060120 else {kf_key(table_name,ref_pdg):ref,kf_key(table_name,target_pdg):value}
    return profile,values


def parameter_keys(profile,parameters):
    keys={profile.scale_key,CARBON,removal_key(profile.target.a),'EM-Q2-min' if profile.em else 'CKM-Vud'}
    if profile.target.pdg!=1000060120:keys|={kf_key(profile.table_name,profile.kf_reference_pdg),kf_key(profile.table_name,profile.kf_target_pdg)}
    if profile.qvalue_shifter:keys.add(qvalue_shift_key(parameters,profile.target.pdg))
    return keys


def load_tensor(path,profile,*,expected_sha256=None,policy='strict'):
    """Explicit asset input; audited truncated EM tails require a named policy."""
    asset=read_tensor(path,expected_sha256=expected_sha256,policy=policy)
    if (asset.a,asset.z,asset.kind)!=(12,6,'QE_EM' if profile.em else 'QE_Full'):raise ValueError('Expected the selected C12 SuSAv2 QE tensor')
    return asset


def energy_shift(profile,parameters):
    shift=parameters[removal_key(profile.target.a)]-parameters[CARBON]
    if profile.qvalue_shifter:shift+=(profile.reference_q_value+shift)*parameters[qvalue_shift_key(parameters,profile.target.pdg)]
    return shift


def target_scale(profile,parameters):
    factor=(profile.target.z/2 if profile.hit==2212 else (profile.target.a-profile.target.z)/2) if profile.em else (profile.target.a-profile.target.z if profile.probe>0 else profile.target.z)
    if profile.target.pdg!=1000060120:factor*=parameters[kf_key(profile.table_name,profile.kf_reference_pdg)]/parameters[kf_key(profile.table_name,profile.kf_target_pdg)]
    return factor


def _prediction(value,status):
    value=jnp.asarray(value)[None,...]
    return Prediction(value,jnp.broadcast_to(status,value.shape),
                      jnp.broadcast_to(jnp.where(status<=Status.PHYSICAL_ZERO,Status.UNQUALIFIED,status),value.shape),
                      jnp.full_like(value,jnp.nan))


def differential(tensor,profile,parameters,energy,kinetic,cosine,*,incident_mass,final_mass,
                 alpha=1/137.03599976,fermi_constant=1.16639e-5):
    """Raw scalar d²sigma/dTl/dcos, GeV^-3 per nucleus and selected hit species.

    All active XML coordinates must be supplied, including shared removal-energy
    identities that cancel at C12. Raw derivatives are unqualified until a
    bounded numerical profile demonstrates native FD and knot-domain closure.
    Finite signed densities are retained; probability admissibility is separate.
    """
    if tensor is None:return _prediction(jnp.nan,Status.MISSING_ASSET)
    keys=parameter_keys(profile,parameters)
    if set(parameters)!=keys:raise ValueError('Active QE parameter mismatch: '+str(sorted(set(parameters)^keys)))
    energy,kinetic,cosine=map(jnp.asarray,(energy,kinetic,cosine))
    if any(x.ndim for x in (energy,kinetic,cosine)):raise ValueError('Use vmap for scalar QE points')
    qmin=parameters['EM-Q2-min'] if profile.em else 1e-4
    inputs=(parameters,energy,kinetic,cosine,incident_mass,final_mass,alpha,fermi_constant,tensor)
    valid=jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(inputs)]))
    valid &= (energy>incident_mass)&(incident_mass>=0)&(final_mass>=0)&(jnp.abs(cosine)<=1)&(alpha>0)&(fermi_constant>0)&(qmin>0)
    valid &= jnp.all(jnp.diff(tensor.q0)>0)&jnp.all(jnp.diff(tensor.q3)>0)
    for key in keys:
        if key.startswith('FermiMomentumTable::'):valid &= parameters[key]>0
    shift=energy_shift(profile,parameters)
    k=kinematics(energy,kinetic,cosine,incident_mass,final_mass)
    support=(kinetic>0)&(kinetic+final_mass<=energy)&(k.guard_q3*k.guard_q3-k.q0*k.q0>=qmin)
    support &= (k.q0-shift>=tensor.q0[0])&(k.q0-shift<=tensor.q0[-1])&(k.guard_q3>=tensor.q3[0])&(k.guard_q3<=tensor.q3[-1])
    def calculate(_):
        value=rosenbluth_contraction(tensor,energy,kinetic,cosine,shift,probe=profile.probe,
                                    incident_mass=incident_mass,final_mass=final_mass,
                                    ckm_vud=1. if profile.em else parameters['CKM-Vud'],alpha=alpha,fermi_constant=fermi_constant)
        return value*target_scale(profile,parameters)*parameters[profile.scale_key]
    value=jax.lax.cond(valid&support,calculate,lambda _:jnp.asarray(0.),operand=None)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return _prediction(jnp.where(status<=Status.PHYSICAL_ZERO,value,jnp.nan),status)
