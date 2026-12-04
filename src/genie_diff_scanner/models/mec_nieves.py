"""Direct native Nieves/Simo/Vacas MEC target and pair profiles.

Explicit external tensor inputs and all consumed XML controls remain live.
Pair/Delta subsets overlap the inclusive prediction and must not be summed as
independent channels. This is not a complete tune or event-sampler interface.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import read_tensor
from genie_diff_scanner.core.contracts import Prediction,Status,Measure
from genie_diff_scanner.models.nuclear_general import Target
from .tensor_weak import kinematics
from .tensor_valencia import contraction
from .mec_controls import mec_scale,qvalue_shift_key,scale_parameters_valid

MASSES={12:.0005109989461,14:.1056583745,16:1.77686}
MEASURE=Measure(('Tl','costheta_l'),'GeV^-3','per_nucleus')
SCALER_REQUIRED=('MECScaleVsW-Default-Weight','MECScaleVsW-LowerLimitQ0','MECScaleVsW-LowerLimitQ3')
SCALER_OPTIONAL=('MECScaleVsW-Weights','MECScaleVsW-WValues','MECScleVsW-LowerLimit-Weight','MECScleVsW-UpperLimit-Weight')


class TensorBundle(NamedTuple):
    guard: object
    all: object
    pn: object


def resolve_tensor_target(target,available_full_all):
    """Native exact asset lookup then mass-number substitutions; discrete input."""
    if target.pdg in available_full_all:return target.pdg
    a,z=target.a,target.z
    if (a,z)==(4,2):return 1000060120
    if a<9:return None
    if a<15:return 1000060120
    if a<22:return 1000080160
    if a<33:return 1000140280
    if a<50:return 1000200400
    if a<90:return 1000280560
    if a<160:return 1000561120
    return 1001042080


@dataclass(frozen=True)
class Profile:
    target: Target
    probe: int
    tensor_target_pdg: int | None
    target_q_value: float
    current: str='CC'
    channel: str='inclusive'
    qvalue_shifter: bool=False
    scale_vs_w: bool=False
    signed_response: bool=False

    def __post_init__(self):
        if not isinstance(self.signed_response,bool):raise ValueError('Signed response compatibility is a discrete boolean')
        if self.probe not in (12,-12,14,-14,16,-16):raise NotImplementedError('Nieves profile requires a neutrino or antineutrino')
        if self.current not in ('CC','NC'):raise NotImplementedError('Only direct weak CC/NC profiles are declared')
        if self.channel not in ('inclusive','pn','delta','delta_pn'):raise ValueError('Unknown native tensor subset')
        if not math.isfinite(self.target_q_value):raise ValueError('Explicit finite native target charge-exchange Q value required')
        if self.tensor_target_pdg is not None:
            a,z=(self.tensor_target_pdg//10)%1000,(self.tensor_target_pdg//10000)%1000
            if not (a>=4 and 1<z<a-1):raise ValueError('Tensor target must support native pair denominators')

    @property
    def final_mass(self):return MASSES[abs(self.probe)] if self.current=='CC' else 0.

    @property
    def scale_key(self):return 'MEC-'+self.current+'-XSecScale'


def parameter_keys(profile,parameters):
    keys={profile.scale_key}
    if profile.qvalue_shifter:keys.add(qvalue_shift_key(parameters,profile.target.pdg))
    if profile.scale_vs_w:keys |= set(SCALER_REQUIRED)|set(SCALER_OPTIONAL).intersection(parameters)
    return keys


def load_bundle(paths,profile,*,expected_sha256=None):
    """Strict files keyed by FullAll/Fullpn/DeltaAll/Deltapn; no implicit lookup.

    FullAll is required as the native guard even for Delta subsets. Both pair
    and all tensors are required even for an exact-target inclusive request,
    matching native dependency reads. Missing files raise rather than zero.
    """
    if profile.tensor_target_pdg is None:raise NotImplementedError('Native target route explicitly refuses this light nucleus')
    delta=profile.channel.startswith('delta');all_key='DeltaAll' if delta else 'FullAll';pn_key='Deltapn' if delta else 'Fullpn'
    loaded={}
    for kind in {'FullAll',all_key,pn_key}:
        asset=read_tensor(paths[kind],expected_sha256=(expected_sha256 or {}).get(kind))
        if 1000000000+10000*asset.z+10*asset.a!=profile.tensor_target_pdg or asset.kind!=kind:raise ValueError('Wrong native tensor identity: '+kind)
        loaded[kind]=asset
    return TensorBundle(loaded['FullAll'].tensor,loaded[all_key].tensor,loaded[pn_key].tensor),loaded


def energy_shift(profile,parameters):
    shift=profile.target_q_value
    if profile.qvalue_shifter:shift*=1+parameters[qvalue_shift_key(parameters,profile.target.pdg)]
    return shift


def pair_scaling(profile):
    if profile.tensor_target_pdg==profile.target.pdg:return (1.,1.)
    p=profile.target.z;n=profile.target.a-p
    refp=(profile.tensor_target_pdg//10000)%1000;refn=(profile.tensor_target_pdg//10)%1000-refp
    mixed=math.sqrt(p*n/(refp*refn))
    same=math.sqrt(n*(n-1)/(refn*(refn-1))) if profile.probe>0 else math.sqrt(p*(p-1)/(refp*(refp-1)))
    return mixed,same


def _prediction(value,status,gradient):
    values=jnp.asarray(value)[None,...]
    return Prediction(values,jnp.broadcast_to(status,values.shape),jnp.broadcast_to(gradient,values.shape),jnp.full_like(values,jnp.nan))


def differential(bundle,profile,parameters,energy,kinetic,cosine,*,incident_mass=0.,final_mass=None,fermi_constant=1.16639e-5):
    """Scalar native density with explicit unavailable/missing/invalid states.

    A finite native negative response is UNQUALIFIED as a probability density,
    not malformed input. ``signed_response=True`` exposes that signed numerical
    compatibility value; it does not make it a valid probability density.

    Native NC reuses the same tensors and charge-exchange Q-value machinery as
    CC; this direct numerical behavior is preserved, without interpreting it as
    a separately validated neutral-current physical model.
    """
    if profile.tensor_target_pdg is None:return _prediction(jnp.nan,Status.UNSUPPORTED,Status.UNSUPPORTED)
    if bundle is None or any(t is None for t in bundle):return _prediction(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET)
    keys=parameter_keys(profile,parameters)
    if set(parameters)!=keys:raise ValueError('Exactly the consumed Nieves XML parameters are required')
    energy,kinetic,cosine=map(jnp.asarray,(energy,kinetic,cosine))
    if any(v.ndim for v in (energy,kinetic,cosine)):raise ValueError('Use vmap over scalar Nieves points')
    mf=profile.final_mass if final_mass is None else final_mass
    valid=jnp.all(jnp.isfinite(jnp.array([energy,kinetic,cosine,incident_mass,mf,fermi_constant])))
    valid &= (energy>incident_mass)&(incident_mass>=0)&(mf>=0)&(kinetic>0)&(kinetic+mf<=energy)&(jnp.abs(cosine)<=1)&(fermi_constant>0)&(parameters[profile.scale_key]>=0)
    for value in parameters.values():valid &= jnp.all(jnp.isfinite(jnp.asarray(value)))
    if profile.scale_vs_w:valid &= scale_parameters_valid(parameters)
    k=kinematics(energy,kinetic,cosine,incident_mass,mf)
    guard=bundle.guard
    # Native guard deliberately uses unshifted stored Q0/Q3. The contraction
    # clamps shifted interpolation coordinates exactly like its table class.
    supported=(k.q0>=guard.q0[0])&(k.q0<=guard.q0[-1])&(k.guard_q3>=guard.q3[0])&(k.guard_q3<=guard.q3[-1])
    shift=energy_shift(profile,parameters);mixed,same=pair_scaling(profile)
    def evaluate():
        both=contraction(bundle.all,energy,kinetic,cosine,shift,probe=profile.probe,final_mass=mf,incident_mass=incident_mass,fermi_constant=fermi_constant)
        pn=contraction(bundle.pn,energy,kinetic,cosine,shift,probe=profile.probe,final_mass=mf,incident_mass=incident_mass,fermi_constant=fermi_constant)
        value=pn*mixed if profile.channel in ('pn','delta_pn') else pn*mixed+(both-pn)*same
        value*=parameters[profile.scale_key]
        if profile.scale_vs_w:
            c=mec_scale(parameters,k.q0,k.guard_q3);return value*c.value,c.valid,c.nonsmooth
        return value,jnp.asarray(True),jnp.asarray(False)
    raw,control_valid,boundary=jax.lax.cond(valid&supported,evaluate,lambda:(jnp.asarray(0.),jnp.asarray(True),jnp.asarray(False)))
    valid &= control_valid&jnp.isfinite(raw)
    probability_valid=(raw>=0)|profile.signed_response
    near=lambda a,b:jnp.abs(a-b)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(jnp.abs(a),jnp.abs(b)))
    for t in (bundle.all,bundle.pn):boundary |= jnp.any(near(k.q0-shift,t.q0))|jnp.any(near(k.tensor_q3,t.q3))
    boundary |= near(k.q0,guard.q0[0])|near(k.q0,guard.q0[-1])|near(k.guard_q3,guard.q3[0])|near(k.guard_q3,guard.q3[-1])
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~probability_valid,Status.UNQUALIFIED,jnp.where(raw==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~probability_valid,Status.UNQUALIFIED,jnp.where(supported&boundary,Status.UNDEFINED_DERIVATIVE,Status.OK)))
    return _prediction(jnp.where(valid&probability_valid,raw,jnp.nan),status,gradient)
