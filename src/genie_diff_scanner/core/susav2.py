"""Explicit compiled named SuSAv2 QE profiles; numerical AD is not qualification.

No native factory, XML resolver or reference receipt is consulted at runtime.
The selected species is a per-nucleus contribution, never the inclusive total.
"""
from dataclasses import dataclass
import math
import re

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Prediction, Status
from genie_diff_scanner.models import qel_susav2_general as point
from genie_diff_scanner.models import qel_susav2_integrals as bins
from genie_diff_scanner.models.nuclear_general import Target as NuclearTarget
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

# These explicit assets are the only reviewed tensor profile, not a fallback.
ASSET_HASHES = {
    'QE_EM_proton': '991b6d79059538e646311188c1a6f00c305b863048272cf3e0fb1389efd59ddc',
    'QE_EM_neutron': '194edf1f044ae7c5ddcdbe57f2d6541a004604db90343aa972ec0403702f411e',
    'QE_Full': 'f1be59b8172f9bec7c5810d2c17de777059261fd68ded44a092e8b39b39e99c0',
}
POINT_OBSERVABLE = 'd2Sigma_dTl_dcostheta'
BIN_OBSERVABLE = 'guard_q0_q3_bin'


@dataclass(frozen=True)
class CompiledSuSAv2QE(CompiledModel):
    """Numerical availability follows CompiledModel; qualification stays separate.

    ``raw_prediction`` retains the child's UNQUALIFIED derivative certificate.
    ``evaluate`` reports numerical availability, never native qualification.
    """
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None

    @property
    def parameter_registry(self):
        from .tensor_qe_rectangle import tensor_parameter
        return tuple(tensor_parameter(self.algorithm, self.configuration, key) for key in self.parameter_names)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        values = fine.values
        status = fine.value_status
        gradient = jnp.where(fine.gradient_status == Status.UNQUALIFIED, status, fine.gradient_status)
        error = jnp.full_like(values, jnp.nan)
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            valid = (status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(values-coarse.values), jnp.nan)
            converged = jnp.isfinite(error) & (error <= self.numerics.absolute_tolerance + self.numerics.relative_tolerance*jnp.abs(values))
            # A failed coarse component cannot be replaced by a zero/error guess.
            status = jnp.where((status <= Status.PHYSICAL_ZERO) & (coarse.value_status > Status.PHYSICAL_ZERO), coarse.value_status, status)
            status = jnp.where(valid & ~converged, Status.NONCONVERGED, status)
            coarse_gradient = jnp.where(coarse.gradient_status == Status.UNQUALIFIED, coarse.value_status, coarse.gradient_status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) & (coarse_gradient > Status.PHYSICAL_ZERO), coarse_gradient, gradient)
            gradient = jnp.where(status <= Status.PHYSICAL_ZERO, gradient, status)
        return Prediction(values, status, gradient, error)

    def raw_prediction(self, parameters, points):
        """Exact refined child result, including raw qualification and NaN error."""
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)


def _exact(mapping, keys, label):
    if set(mapping) != set(keys):
        raise ValueError(label+' must contain exactly: '+', '.join(sorted(keys)))


def compile_susav2_qe(spec, *, interaction, observable, measure, numerics=None, free_parameters=None):
    """Compile the explicit named SuSAv2/ModelConfig1 C12-reference profile.

    Structural errors raise before asset loading or tracing. Continuous inputs
    remain live; discrete/numerical options never become physics coordinates.
    ``measure`` is mandatory to prevent a point/bin or sr/cosine unit mismatch.
    """
    if not jax.config.x64_enabled:
        raise ValueError('SuSAv2 QE requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if not isinstance(measure, Measure):
        raise TypeError('Typed Measure required')
    numerics = Numerics(order=4, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    _exact(spec, ('schema_version','algorithm','configuration','reference_profile','parameters','selectors','assets','constants','profile'), 'SuSAv2 manifest')
    if spec['schema_version'] != 1:
        raise ValueError('Unsupported SuSAv2 schema')
    if spec['algorithm'] != 'genie::SuSAv2QELPXSec' or spec['configuration'] != 'SuSAv2':
        raise NotImplementedError('Only named SuSAv2 construction is supported; native Default lacks Model-Config')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if dict(spec['selectors']) != {'Model-Config': 1, 'FermiMomentumTable': 'SuSA'} or isinstance(spec['selectors'].get('Model-Config'), bool):
        raise NotImplementedError('Only the explicit SuSAv2 Model-Config=1 / SuSA profile is supported')
    if interaction.process != 'QEL' or interaction.native_channel is not None:
        raise ValueError('Unambiguous selected QEL interaction required')
    if interaction.target.kind != 'nucleus' or interaction.target.pdg not in (1000060120,1000180400):
        raise NotImplementedError('Adapter profiles are bounded to C12 and Ar40')
    if interaction.probe_pdg not in (11,12,-12,14,-14,16,-16):
        raise NotImplementedError('Electron or signed neutrino CC probe required')
    em = interaction.probe_pdg == 11
    if interaction.current != (Current.EM if em else Current.CC):
        raise ValueError('Probe/current mismatch')
    p = dict(spec['profile'])
    _exact(p, ('target_pdg','probe_pdg','hit_pdg','kf_target_pdg','kf_reference_pdg','qvalue_shifter','reference_q_value'), 'Selected profile')
    if (p['target_pdg'],p['probe_pdg'],p['hit_pdg']) != (interaction.target.pdg,interaction.probe_pdg,interaction.hit_pdg):
        raise ValueError('Manifest and typed interaction differ')
    if type(p['qvalue_shifter']) is not bool:
        raise ValueError('qvalue_shifter is a discrete boolean')
    if not p['qvalue_shifter'] and p['reference_q_value'] is not None:
        raise ValueError('Inactive shifter reference must be None')
    target_record = 1000060120 if interaction.target.A == 12 else 1000200400
    if (p['kf_reference_pdg'],p['kf_target_pdg']) != (1000060120,target_record):
        raise ValueError('Native proton-record lookup mismatch (Ar40 selects Ca40)')
    profile = point.Profile(NuclearTarget(interaction.target.A,interaction.target.Z,interaction.hit_pdg==2112), interaction.probe_pdg, interaction.hit_pdg, 'SuSA', p['kf_target_pdg'],p['kf_reference_pdg'], p['qvalue_shifter'],p['reference_q_value'])
    keys = tuple(sorted(point.parameter_keys(profile,spec['parameters'])))
    _exact(spec['parameters'],keys,'Continuous consumer closure')
    if not all(jnp.ndim(v)==0 and math.isfinite(float(v)) for v in spec['parameters'].values()):
        raise ValueError('Finite scalar parameter defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique active continuous consumer identities')
    constants = dict(spec['constants'])
    _exact(constants, ('incident_mass','final_mass','alpha','fermi_constant'), 'Explicit contraction constants')
    if not all(math.isfinite(v) for v in constants.values()) or min(constants['incident_mass'],constants['final_mass']) < 0 or min(constants['alpha'],constants['fermi_constant']) <= 0:
        raise ValueError('Invalid explicit contraction constants')
    if em and (constants['incident_mass'] <= 0 or constants['incident_mass'] != constants['final_mass']):
        raise ValueError('Electron incoming and outgoing physical masses must agree and be positive')
    if not em and constants['incident_mass'] != 0:
        raise ValueError('Native neutrino profile requires zero incident mass')
    if observable == POINT_OBSERVABLE:
        expected = point.MEASURE
        coordinates = ('energy_GeV','Tl_GeV','costheta_l')
    elif observable == BIN_OBSERVABLE:
        expected = bins.MEASURE
        coordinates = ('energy_GeV','guard_q0_lower_GeV','guard_q0_upper_GeV','guard_q3_lower_GeV','guard_q3_upper_GeV')
    else:
        raise NotImplementedError('Only point density and finite guard-q0/q3 rectangle are supported')
    if measure != expected:
        raise ValueError('Observable measure mismatch: '+repr(expected))
    if len(spec['assets']) != 1:
        raise ValueError('Exactly one selected C12 reference tensor required')
    asset = dict(spec['assets'][0])
    _exact(asset, ('path','sha256','policy','kind'), 'Explicit tensor asset')
    if asset['kind'] != profile.kind or asset['sha256'] != ASSET_HASHES[profile.kind]:
        raise ValueError('Selected tensor species/hash mismatch')
    if not isinstance(asset['path'],str) or not asset['path'] or not re.fullmatch('[0-9a-f]{64}',asset['sha256']):
        raise ValueError('Explicit tensor path and SHA256 required')
    if asset['policy'] not in ('strict','g21_verified_zero_tail'):
        raise ValueError('Unknown explicit tensor policy')
    # This is the only runtime I/O: read and verify the declared original tensor.
    tensor = point.load_tensor(asset['path'],profile,expected_sha256=asset['sha256'],policy=asset['policy']).tensor
    def child(order=None):
        rule = gauss_legendre(order) if order is not None else None
        def one(parameters,row):
            if observable == POINT_OBSERVABLE:
                return point.differential(tensor,profile,parameters,*row,**constants)
            return bins.integral(tensor,profile,parameters,row[0],row[1:],rule,**constants)
        def batch(parameters,rows):
            result = jax.vmap(lambda row:one(parameters,row))(rows)
            return Prediction(*(jnp.swapaxes(v,0,1) for v in result))
        return jax.jit(batch)
    fine = child(None if observable == POINT_OBSERVABLE else 2*numerics.order)
    coarse = None if observable == POINT_OBSERVABLE else child(numerics.order)
    raw = jax.jit(lambda parameters,rows:fine(parameters,rows).total)
    raw_coarse = None if coarse is None else jax.jit(lambda parameters,rows:coarse(parameters,rows).total)
    return CompiledSuSAv2QE(spec['algorithm'],spec['configuration'],spec['reference_profile'],interaction,observable,coordinates,measure,keys,selected,raw,raw_coarse,numerics,fine,coarse)
