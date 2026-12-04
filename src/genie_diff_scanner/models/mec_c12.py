"""G21 SuSAv2 C12 electron MEC inclusive tensor, compatibility version 1.

One per-nucleus channel; pair-ratio tables are NOT additional contributions.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.assets.tensors import Tensor, read_tensor
from .tensor_em import Parameters, Prediction, tensor_density, OK

CHANNELS = ('MEC_inclusive',)
REFERENCE_SHA256 = '3da5eb0dfb8a5965c8b01b8ab64818af39e0ded3bcdd694b4d38f298c4f48cd2'
CAPABILITIES = {
    'MEC-EM-XSecScale': ('scale','supported'),
    'RFG-NucRemovalE@Pdg=1000060120': ('carbon_removal_energy','supported_external_EM_shift'),
    'alpha': ('alpha','explicit_constant'),
    'electron_mass': ('electron_mass','explicit_constant'),
    'EM-Q2-min': ('q2_min','boundary_control'),
    'tensor_internal_parameters': (None,'unsupported_fixed_asset'),
    'FermiMomentumTable': (None,'inactive_C12_scaling; embedded_kF_not_supported'),
    'QvalueShifterAlg': (None,'unsupported_optional_model'),
    'MECScaleAlg': (None,'unsupported_optional_model'),
    'PairRatio': (None,'outside_inclusive_observable'),
}


class Model(NamedTuple):
    inclusive: Tensor


def require_parameters(names):
    fields=[]
    for name in names:
        if name not in CAPABILITIES or CAPABILITIES[name][0] is None:
            raise NotImplementedError('Unsupported C12 MEC dependency: '+name)
        fields.append(CAPABILITIES[name][0])
    return tuple(fields)


def load_c12(path, *, expected_sha256=REFERENCE_SHA256, target=1000060120, probe=11):
    if target!=1000060120 or probe!=11:
        raise NotImplementedError('This model supports electron scattering on C12 only')
    a=read_tensor(path,expected_sha256=expected_sha256)  # strict: no QE tail repair
    if (a.z,a.a,a.kind)!=(6,12,'MEC_EM'):raise ValueError('Expected inclusive C12 MEC_EM tensor')
    return Model(a.tensor),[a]


def energy_shift(p):
    # Native target/reference cancellation plus the extra EM tensor correction.
    eb=p.carbon_removal_energy
    return 2*(eb-eb)-2*eb


def density(model: Model, p: Parameters, energy, eprime, cosine) -> Prediction:
    return tensor_density((model.inclusive,),(1.,),p,energy_shift(p),energy,eprime,cosine)


def value_and_jacobian(model,p,energy,eprime,cosine):
    p=jax.tree.map(lambda x:jnp.asarray(x,dtype=jnp.float64),p)
    result=density(model,p,energy,eprime,cosine)
    jac=jax.jacrev(lambda pars:density(model,pars,energy,eprime,cosine).channels)(p)
    return result,jax.tree.map(lambda x:jnp.where(result.status==OK,x,jnp.nan),jac)
