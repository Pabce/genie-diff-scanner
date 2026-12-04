"""Explicit baseline SuSAv2 MEC point/bin adapters, with no native callbacks.

The XML closure stays live even when a caller selects a smaller AD vector.
Numerical availability never confers native qualification or tune closure.
"""
from dataclasses import dataclass
import math
import re

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Measure, Prediction, Status
from genie_diff_scanner.models import mec_general as child
from genie_diff_scanner.models.nuclear_general import Target as NuclearTarget
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

POINT_OBSERVABLE = 'd2Sigma_dTl_dcostheta'
BIN_OBSERVABLE = 'guard_q0_q3_bin'
EM_HASH = '3da5eb0dfb8a5965c8b01b8ab64818af39e0ded3bcdd694b4d38f298c4f48cd2'
ORIGINAL_WEAK_HASH = 'c3532aa17a0488c581cff9c09bad2e23ac3b54be1f9b22edf9e1c12a493eb77f'
DIAGNOSTIC_WEAK_HASH = '89710cba9d0974c7bd931480a10b73f3bc4711107569dc45aefcf652273fea6f'
WEAK_DIAGNOSTIC = 'explicit_one_subnormal_zeroed_diagnostic_not_nominal_G21'


@dataclass(frozen=True)
class CompiledSuSAv2MEC(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None

    @property
    def parameter_registry(self):
        from .tensor_qe_rectangle import tensor_parameter
        return tuple(tensor_parameter(self.algorithm, self.configuration, key) for key in self.parameter_names)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        values, status = fine.values, fine.value_status
        # UNQUALIFIED denotes a missing native certificate, not a numerical AD
        # failure. Undefined/failed child statuses remain ordinary operator gates.
        gradient = jnp.where(fine.gradient_status == Status.UNQUALIFIED, status, fine.gradient_status)
        error = jnp.full_like(values, jnp.nan)
        if self.coarse_prediction_kernel is not None:
            coarse = self.coarse_prediction_kernel(parameters, points)
            valid = (status <= Status.PHYSICAL_ZERO) & (coarse.value_status <= Status.PHYSICAL_ZERO)
            error = jnp.where(valid, jnp.abs(values-coarse.values), jnp.nan)
            converged = jnp.isfinite(error) & (error <= self.numerics.absolute_tolerance + self.numerics.relative_tolerance*jnp.abs(values))
            status = jnp.where((status <= Status.PHYSICAL_ZERO) & (coarse.value_status > Status.PHYSICAL_ZERO), coarse.value_status, status)
            status = jnp.where(valid & ~converged, Status.NONCONVERGED, status)
            coarse_gradient = jnp.where(coarse.gradient_status == Status.UNQUALIFIED, coarse.value_status, coarse.gradient_status)
            gradient = jnp.where((gradient <= Status.PHYSICAL_ZERO) & (coarse_gradient > Status.PHYSICAL_ZERO), coarse_gradient, gradient)
        gradient = jnp.where(status <= Status.PHYSICAL_ZERO, gradient, status)
        return Prediction(values, status, gradient, error)

    def raw_prediction(self, parameters, points):
        """Exact refined child status/error metadata, without qualification edits."""
        p, x = self._validate(parameters, points)
        return self.prediction_kernel(p, x)


def _exact(mapping, keys, label):
    if set(mapping) != set(keys):
        raise ValueError(label+' must contain exactly: '+', '.join(sorted(keys)))


def compile_susav2_mec(spec, *, interaction, observable, measure, numerics=None, free_parameters=None):
    """Compile explicit C12/Ar40 MEC and pointwise optional W maps.

    All structural checks precede the only runtime I/O: one declared, hashed
    tensor. Weak profiles require the explicit diagnostic asset selector.
    """
    if not jax.config.x64_enabled:
        raise ValueError('SuSAv2 MEC requires JAX x64')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    if not isinstance(measure, Measure):
        raise TypeError('Typed Measure required')
    numerics = Numerics(order=3, relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    _exact(spec, ('schema_version','algorithm','configuration','reference_profile','parameters','selectors','assets','constants','profile'), 'MEC manifest')
    if type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Unsupported MEC schema')
    if (spec['algorithm'],spec['configuration']) != ('genie::SuSAv2MECPXSec','Default'):
        raise NotImplementedError('Only explicit baseline SuSAv2 MEC Default is supported')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    selectors = dict(spec['selectors'])
    _exact(selectors, ('FermiMomentumTable','MECScaleAlg','QvalueShifterAlg','weak_asset_profile'), 'Discrete selectors')
    scaler = selectors['MECScaleAlg']
    if scaler not in (None, 'genie::MECScaleVsW/Default', 'genie::MECScaleVsW/MECScaleNieves1000060120'):
        raise NotImplementedError('Explicit native MECScaleVsW consumer required')
    if scaler is not None and observable != POINT_OBSERVABLE:
        raise NotImplementedError('SuSAv2 MECScaleVsW is available for the native point; its projection needs moving support')
    if selectors['FermiMomentumTable'] != 'SuSA':
        raise NotImplementedError('Only explicit SuSA proton kF table records are supported')
    if selectors['QvalueShifterAlg'] not in (None,'genie::QvalueShifter/Default'):
        raise NotImplementedError('Unsupported QvalueShifter selector')
    if interaction.process != 'MEC' or interaction.native_channel is not None or interaction.hit_pdg is not None:
        raise ValueError('Inclusive MEC interaction requires no hit-species or native-channel selector')
    if interaction.target.kind != 'nucleus' or interaction.target.pdg not in (1000060120,1000180400):
        raise NotImplementedError('Adapter profiles are bounded to C12 and Ar40')
    if interaction.probe_pdg not in (11,12,-12,14,-14,16,-16):
        raise NotImplementedError('Electron or signed CC neutrino probe required')
    em = interaction.probe_pdg == 11
    if interaction.current != (Current.EM if em else Current.CC):
        raise ValueError('Probe/current mismatch')
    if selectors['weak_asset_profile'] != ('not_applicable' if em else WEAK_DIAGNOSTIC):
        raise ValueError('Weak MEC requires the explicit diagnostic selector; no nominal weak profile')
    profile_data = dict(spec['profile'])
    _exact(profile_data, ('target_pdg','probe_pdg','kf_target_pdg','kf_reference_pdg','reference_q_value'), 'Selected profile')
    if (profile_data['target_pdg'],profile_data['probe_pdg']) != (interaction.target.pdg,interaction.probe_pdg):
        raise ValueError('Manifest and typed interaction differ')
    record = 1000060120 if interaction.target.A == 12 else 1000200400
    if (profile_data['kf_reference_pdg'],profile_data['kf_target_pdg']) != (1000060120,record):
        raise ValueError('Native proton kF-record lookup mismatch (Ar40 aliases Ca40)')
    shifter = selectors['QvalueShifterAlg'] is not None
    if not shifter and profile_data['reference_q_value'] is not None:
        raise ValueError('Inactive shifter reference must be None')
    profile = child.Profile(NuclearTarget(interaction.target.A,interaction.target.Z),interaction.probe_pdg,'SuSA',record,1000060120,shifter,scaler is not None,profile_data['reference_q_value'])
    keys = tuple(sorted(spec['parameters']))
    if scaler is not None:
        from .mec_map import controls
        raw_keys, bind, identities = controls(spec['parameters'])
    else:
        raw_keys = set(keys)
    _exact(raw_keys,child.parameter_keys(profile,raw_keys),'Continuous consumer closure')
    if not all(not isinstance(v,bool) and jnp.ndim(v)==0 and math.isfinite(float(v)) for v in spec['parameters'].values()):
        raise ValueError('Finite scalar continuous parameter defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(keys):
        raise ValueError('Select unique active continuous consumer identities')
    constants = dict(spec['constants'])
    _exact(constants, ('incident_mass','final_mass','alpha','fermi_constant'), 'Explicit contraction constants')
    if not all(not isinstance(v,bool) and jnp.ndim(v)==0 and math.isfinite(float(v)) for v in constants.values()) or min(constants['incident_mass'],constants['final_mass'])<0 or min(constants['alpha'],constants['fermi_constant'])<=0:
        raise ValueError('Invalid explicit contraction constants')
    if em and (constants['incident_mass']<=0 or constants['incident_mass']!=constants['final_mass']):
        raise ValueError('Electron incoming/outgoing physical masses must agree and be positive')
    if not em and (constants['incident_mass']!=0 or constants['final_mass']!=child.LEPTON_MASSES[abs(profile.probe)]):
        raise ValueError('Native weak profile requires zero incoming and the explicit flavor final mass')
    if observable == POINT_OBSERVABLE:
        expected, coordinates = child.MEASURE, ('energy_GeV','Tl_GeV','costheta_l')
    elif observable == BIN_OBSERVABLE:
        expected, coordinates = child.PROJECTION_MEASURE, ('energy_GeV','guard_q0_lower_GeV','guard_q0_upper_GeV','guard_q3_lower_GeV','guard_q3_upper_GeV')
    else:
        raise NotImplementedError('Only point density and finite guard-q0/q3 rectangles are supported')
    if measure != expected:
        raise ValueError('Observable measure mismatch: '+repr(expected))
    if len(spec['assets']) != 1:
        raise ValueError('Exactly one inclusive C12 reference tensor required')
    asset = dict(spec['assets'][0])
    _exact(asset, ('path','sha256','policy','kind'), 'Explicit tensor asset')
    if asset['sha256'] == ORIGINAL_WEAK_HASH:
        raise ValueError('Original MEC_FullAll native C++ subnormal-reader failure; never a valid zero')
    if asset['kind'] != ('MEC_EM' if em else 'MEC_FullAll') or asset['sha256'] != (EM_HASH if em else DIAGNOSTIC_WEAK_HASH):
        raise ValueError('Selected tensor kind/hash mismatch')
    if asset['policy'] != 'strict' or not isinstance(asset['path'],str) or not asset['path'] or not re.fullmatch('[0-9a-f]{64}',asset['sha256']):
        raise ValueError('Explicit strict tensor path and SHA256 required')
    tensor = child.load_tensor(asset['path'],profile,expected_sha256=asset['sha256']).tensor
    if scaler is not None:
        from .mec_map import scaler_parameter
        from .prediction_adapter import compile_prediction
        from .tensor_qe_rectangle import tensor_parameter

        def identity(name):
            key, index = identities[name]
            if key.startswith(('MECScaleVsW-', 'MECScleVsW-')):
                return scaler_parameter(scaler, key, index)
            return tensor_parameter(spec['algorithm'], spec['configuration'], key)

        return compile_prediction(spec, interaction=interaction, observable=observable, coordinates=coordinates,
                                  measure=measure, numerics=numerics, free_parameters=free_parameters,
                                  registry=tuple(map(identity, spec['parameters'])),
                                  fine=lambda p, row: child.differential(tensor, profile, bind(p), *row, **constants))
    def batch_kernel(order=None):
        rule = gauss_legendre(order) if order is not None else None
        def one(parameters,row):
            if observable == POINT_OBSERVABLE:
                return child.differential(tensor,profile,parameters,*row,**constants)
            return child.integral_q0_q3(tensor,profile,parameters,row[0],row[1:],rule,**constants)
        def batch(parameters,rows):
            result = jax.vmap(lambda row:one(parameters,row))(rows)
            return Prediction(*(jnp.swapaxes(v,0,1) for v in result))
        return jax.jit(batch)
    fine = batch_kernel(None if observable == POINT_OBSERVABLE else 2*numerics.order)
    coarse = None if observable == POINT_OBSERVABLE else batch_kernel(numerics.order)
    raw = jax.jit(lambda parameters,rows:fine(parameters,rows).total)
    raw_coarse = None if coarse is None else jax.jit(lambda parameters,rows:coarse(parameters,rows).total)
    return CompiledSuSAv2MEC(spec['algorithm'],spec['configuration'],spec['reference_profile'],interaction,observable,coordinates,measure,keys,selected,raw,raw_coarse,numerics,fine,coarse)
