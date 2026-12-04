"""G21 SuSAv2 nuclear C12 electron QE, native-table compatibility version 1.

Independent JAX expressions following the inspected GENIE conventions; see
 docs/QE_C12.md. Density is per nucleus, nb/(GeV unit cosine), species axis p,n.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.tensors import Tensor, read_tensor, interpolate

from .tensor_em import (Parameters, Prediction, OK, NONSMOOTH, INVALID, NONCONVERGED,
                        GEV2_TO_NB, parameters_valid, momenta, tensor_density)


class Model(NamedTuple):
    proton: Tensor
    neutron: Tensor


CAPABILITIES = {
    'QEL-EM-XSecScale': ('scale','supported'),
    'RFG-NucRemovalE@Pdg=1000060120': ('carbon_removal_energy','supported_cancels_for_C12'),
    'alpha': ('alpha','explicit_constant'),
    'electron_mass': ('electron_mass','explicit_constant'),
    'EM-Q2-min': ('q2_min','boundary_control'),
    'tensor_internal_parameters': (None,'unsupported_fixed_asset'),
    'FermiMomentumTable': (None,'inactive_C12_scaling; embedded_kF_not_supported'),
    'QvalueShifterAlg': (None,'unsupported_optional_model'),
}


def require_parameters(names):
    """Host-side fit contract: reject unknown/unsupported dependencies explicitly."""
    fields=[]
    for name in names:
        if name not in CAPABILITIES or CAPABILITIES[name][0] is None:
            raise NotImplementedError('Unsupported C12 QE dependency: '+name)
        fields.append(CAPABILITIES[name][0])
    return tuple(fields)


def load_c12(proton_path, neutron_path, *, expected_hashes=None, target=1000060120, probe=11, asset_policy="strict"):
    if target!=1000060120 or probe!=11:
        raise NotImplementedError('This model supports electron scattering on C12 only')
    hashes=expected_hashes or (
        ('991b6d79059538e646311188c1a6f00c305b863048272cf3e0fb1389efd59ddc',
         '194edf1f044ae7c5ddcdbe57f2d6541a004604db90343aa972ec0403702f411e')
        if asset_policy=='g21_verified_zero_tail' else (None,None))
    assets=[read_tensor(path,expected_sha256=h,policy=asset_policy) for path,h in zip((proton_path,neutron_path),hashes)]
    if len(assets)!=2:raise ValueError('Need two expected hashes')
    for a in assets:
        if (a.z,a.a,a.kind)!=(6,12,'QE_EM'):raise ValueError('Expected C12 QE_EM tensor')
    if assets[0].sha256==assets[1].sha256:raise ValueError('Species tensors must be distinct')
    for axis in ('q0','q3'):
        if not np.array_equal(getattr(assets[0].tensor,axis),getattr(assets[1].tensor,axis)):
            raise ValueError('C12 species grids differ; shared-bin integration unsupported')
    return Model(*(a.tensor for a in assets)),assets


def energy_shift(p):
    return p.carbon_removal_energy-p.carbon_removal_energy


def density(model: Model, p: Parameters, energy, eprime, cosine) -> Prediction:
    return tensor_density((model.proton,model.neutron),(3.,3.),p,energy_shift(p),energy,eprime,cosine)


def value_and_jacobian(model,p,energy,eprime,cosine):
    p=jax.tree.map(lambda x:jnp.asarray(x,dtype=jnp.float64),p)
    result=density(model,p,energy,eprime,cosine)
    jac=jax.jacrev(lambda pars:density(model,pars,energy,eprime,cosine).species)(p)
    return result,jax.tree.map(lambda x:jnp.where(result.status==OK,x,jnp.nan),jac)
