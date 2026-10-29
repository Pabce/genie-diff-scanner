"""G21 SuSAv2 nuclear C12 electron QE, native-table compatibility version 1.

Independent JAX expressions following the inspected GENIE conventions; see
 docs/QE_C12.md. Density is per nucleus, nb/(GeV unit cosine), species axis p,n.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from diff_xsec.assets.tensors import Tensor, read_tensor, interpolate

OK, NONSMOOTH, INVALID, NONCONVERGED = 0, 1, 2, 3
GEV2_TO_NB=(1.973269804e-16)**2/1e-37


class Parameters(NamedTuple):
    scale: float = 1.
    carbon_removal_energy: float = 0.02
    alpha: float = 1/137.03599976
    electron_mass: float = 5.109989461e-4
    q2_min: float = 0.02


class Model(NamedTuple):
    proton: Tensor
    neutron: Tensor


class Prediction(NamedTuple):
    species: jax.Array
    status: jax.Array

    @property
    def total(self):
        return jnp.sum(self.species)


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


def parameters_valid(p):
    return (jnp.all(jnp.isfinite(jnp.asarray(p))) & (p.scale>=0) &
            (p.carbon_removal_energy>=0) & (p.alpha>0) & (p.electron_mass>0) & (p.q2_min>0))


def momenta(p, energy, eprime, cosine):
    ki=jnp.sqrt(energy**2-p.electron_mass**2)
    kf=jnp.sqrt(eprime**2-p.electron_mass**2)
    q0=energy-eprime
    # Compatibility: MECUtils uses E rather than ki in the outer support/cut.
    guard_q3sq=energy**2+kf**2-2*energy*kf*cosine
    tensor_q3sq=ki**2+kf**2-2*ki*kf*cosine
    return q0,guard_q3sq,tensor_q3sq


def density(model: Model, p: Parameters, energy, eprime, cosine) -> Prediction:
    valid=(parameters_valid(p) & jnp.isfinite(energy) & jnp.isfinite(eprime) &
           jnp.isfinite(cosine) & (energy>p.electron_mass) &
           (eprime>p.electron_mass) & (eprime<=energy) & (jnp.abs(cosine)<=1))
    def evaluate():
        q0,g3sq,t3sq=momenta(p,energy,eprime,cosine)
        g3=jnp.sqrt(jnp.maximum(g3sq,0.));t3=jnp.sqrt(jnp.maximum(t3sq,0.))
        shift=p.carbon_removal_energy-p.carbon_removal_energy
        x=q0-shift;t=model.proton
        supported=((x>=t.q0[0]) & (x<=t.q0[-1]) & (g3>=t.q3[0]) &
                   (g3<=t.q3[-1]) & (g3sq-q0*q0>=p.q2_min))
        def contract():
            q2=t3sq-q0*q0;c2=(1+cosine)/2;s2=(1-cosine)/2
            mott=(2*eprime*p.alpha/q2)**2
            def species(table):
                w=interpolate(table,x,t3)
                response=(q2/t3sq)**2*w[0]*c2+(2*s2+q2*c2/t3sq)*w[2]/2
                return 3*2*jnp.pi*mott*response*p.scale*GEV2_TO_NB
            return jnp.stack([species(model.proton),species(model.neutron)])
        values=jax.lax.cond(supported,contract,lambda:jnp.zeros(2,dtype=jnp.float64))
        # A point Jacobian at a knot/cut is not generally well defined.
        # Roundoff-scale proximity is diagnostic only: no value is smoothed.
        near=lambda a,b:jnp.abs(a-b)<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(jnp.abs(a),jnp.abs(b)))
        boundary=(near(g3sq-q0*q0,p.q2_min) | jnp.any(near(x,t.q0)) |
                  jnp.any(near(t3,t.q3)) | near(g3,t.q3[0]) | near(g3,t.q3[-1]))
        return Prediction(values,jnp.where(supported & boundary,NONSMOOTH,OK))
    return jax.lax.cond(valid,evaluate,lambda:Prediction(jnp.full(2,jnp.nan),jnp.asarray(INVALID)))


def value_and_jacobian(model,p,energy,eprime,cosine):
    p=jax.tree.map(lambda x:jnp.asarray(x,dtype=jnp.float64),p)
    result=density(model,p,energy,eprime,cosine)
    jac=jax.jacrev(lambda pars:density(model,pars,energy,eprime,cosine).species)(p)
    return result,jax.tree.map(lambda x:jnp.where(result.status==OK,x,jnp.nan),jac)
