"""Explicit Ar40 EM tensor-domain adapters and a three-component QE+MEC subset.

The raw full-domain kernels retain UNQUALIFIED gradients. This layer exposes
numerical availability and refinement through the existing compiled contract;
it performs no native resolution and reads only the declared tensor assets.
"""
from dataclasses import dataclass, replace
import math
import re

import jax
import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Prediction
from .mec import CompiledSuSAv2MEC, EM_HASH
from .susav2 import ASSET_HASHES
from .checked_composition import compile_checked_sum
from genie_diff_scanner.models import qel_susav2_general as qe_point, mec_general as mec_point
from genie_diff_scanner.models import qel_tensor_totals as qe_total, mec_tensor_totals as mec_total
from genie_diff_scanner.models.nuclear_general import Target as NuclearTarget
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

OBSERVABLE = 'native_MECXSec_domain_projection'
REQUIRED_COMPONENTS = ('qe_proton', 'qe_neutron', 'mec_inclusive')
SUBSET_MEASURE = Measure((), 'GeV^-2', 'per_nucleus', kind='integral',
    support_description='Three required QE proton/neutron and inclusive MEC full outgoing-domain projections; each retains its physical threshold')


@dataclass(frozen=True)
class CompiledTensorTotal(CompiledSuSAv2MEC):
    """Existing component-first compiled status/AD gates on a raw total kernel."""
    component_role: str = ''


def _exact(mapping, keys, label):
    if set(mapping) != set(keys):
        raise ValueError(label+' must contain exactly: '+', '.join(sorted(keys)))


def _compile(spec, *, interaction, measure, numerics, free_parameters, qe):
    if not jax.config.x64_enabled:
        raise ValueError('Tensor-domain adapters require JAX x64')
    if not isinstance(interaction, Interaction) or not isinstance(measure, Measure):
        raise TypeError('Typed Interaction and Measure required')
    child, point = (qe_total, qe_point) if qe else (mec_total, mec_point)
    if measure != child.MEASURE:
        raise ValueError('Exact full-domain projection measure required')
    numerics = Numerics(order=4,relative_tolerance=3e-6) if numerics is None else numerics
    if not isinstance(numerics,Numerics):
        raise TypeError('Typed Numerics required')
    _exact(spec, ('schema_version','algorithm','configuration','reference_profile','parameters','selectors','assets','constants','profile'), 'Tensor total manifest')
    if type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Unsupported schema')
    algorithm, configuration = ('genie::SuSAv2QELPXSec','SuSAv2') if qe else ('genie::SuSAv2MECPXSec','Default')
    if (spec['algorithm'],spec['configuration']) != (algorithm,configuration):
        raise NotImplementedError('Only explicit named QE config1 or baseline MEC construction is supported')
    if not isinstance(spec['reference_profile'],str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit reference profile required')
    if (interaction.target.pdg,interaction.target.A,interaction.target.Z,interaction.target.kind,
        interaction.probe_pdg,interaction.current) != (1000180400,40,18,'nucleus',11,Current.EM):
        raise NotImplementedError('This adapter is explicitly Ar40 electron EM')
    if interaction.native_channel is not None or interaction.process != ('QEL' if qe else 'MEC'):
        raise ValueError('Unambiguous selected tensor process required')
    profile_data = dict(spec['profile'])
    if qe:
        if interaction.hit_pdg not in (2212,2112):
            raise ValueError('QE requires exactly one selected proton or neutron')
        if dict(spec['selectors']) != {'Model-Config':1,'FermiMomentumTable':'SuSA'} or type(spec['selectors'].get('Model-Config')) is not int:
            raise NotImplementedError('Named Model-Config1 / SuSA only')
        _exact(profile_data, ('target_pdg','probe_pdg','hit_pdg','kf_target_pdg','kf_reference_pdg','qvalue_shifter','reference_q_value'), 'QE profile')
        if profile_data['qvalue_shifter'] is not False or profile_data['reference_q_value'] is not None:
            raise NotImplementedError('Optional QE shifter needs a separate total contract')
        if profile_data['hit_pdg'] != interaction.hit_pdg:
            raise ValueError('Selected QE species differs')
        profile = point.Profile(NuclearTarget(40,18,interaction.hit_pdg==2112),11,interaction.hit_pdg,'SuSA',1000200400,1000060120)
        role = 'qe_proton' if interaction.hit_pdg==2212 else 'qe_neutron'
    else:
        if interaction.hit_pdg is not None:
            raise ValueError('Inclusive MEC has no selected hit or pair multiplier')
        if dict(spec['selectors']) != {'FermiMomentumTable':'SuSA','MECScaleAlg':None,'QvalueShifterAlg':None,'weak_asset_profile':'not_applicable'}:
            raise NotImplementedError('Baseline EM MEC only; optional maps/shifter remain separate')
        _exact(profile_data, ('target_pdg','probe_pdg','kf_target_pdg','kf_reference_pdg','reference_q_value'), 'MEC profile')
        if profile_data['reference_q_value'] is not None:
            raise ValueError('Inactive shifter reference must be None')
        profile = point.Profile(NuclearTarget(40,18),11,'SuSA',1000200400,1000060120)
        role = 'mec_inclusive'
    if (profile_data['target_pdg'],profile_data['probe_pdg'],profile_data['kf_target_pdg'],profile_data['kf_reference_pdg']) != (1000180400,11,1000200400,1000060120):
        raise ValueError('Manifest and selected native target/proton-table records differ')
    parameters = dict(spec['parameters'])
    point_parameters = {k:v for k,v in parameters.items() if k!='NSV-Q3Max'}
    keys = tuple(sorted(point.parameter_keys(profile,point_parameters) | {'NSV-Q3Max'}))
    _exact(parameters,keys,'Complete continuous XML consumer closure')
    if not all(not isinstance(v,bool) and jnp.ndim(v)==0 and math.isfinite(float(v)) for v in parameters.values()):
        raise ValueError('Finite scalar continuous defaults required')
    selected = keys if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected)<=set(keys):
        raise ValueError('Unique selected active XML identities required')
    constants = dict(spec['constants'])
    common = ('incident_mass','final_mass','alpha','fermi_constant')
    _exact(constants,common+(('hit_mass','recoil_mass') if qe else ()), 'Explicit physical constants')
    if not all(not isinstance(v,bool) and jnp.ndim(v)==0 and math.isfinite(float(v)) and v>0 for v in constants.values()):
        raise ValueError('Finite positive EM physical constants required')
    if constants['incident_mass'] != constants['final_mass']:
        raise ValueError('Physical incoming/outgoing electron masses must agree')
    if len(spec['assets']) != 1:
        raise ValueError('Exactly one declared species/inclusive tensor required')
    asset = dict(spec['assets'][0])
    _exact(asset, ('path','sha256','policy','kind'), 'Explicit tensor')
    kind = profile.kind if qe else 'MEC_EM'
    expected = ASSET_HASHES[kind] if qe else EM_HASH
    if asset['kind'] != kind or asset['sha256'] != expected:
        raise ValueError('Original selected tensor kind/hash mismatch')
    if not isinstance(asset['path'],str) or not asset['path'] or not re.fullmatch('[0-9a-f]{64}',asset['sha256']):
        raise ValueError('Explicit tensor path/hash required')
    if asset['policy'] not in (('strict','g21_verified_zero_tail') if qe else ('strict',)):
        raise ValueError('Explicit supported reader policy required')
    options = dict(expected_sha256=asset['sha256'])
    if qe:options['policy'] = asset['policy']
    tensor = point.load_tensor(asset['path'],profile,**options).tensor
    def batch_kernel(order):
        rule = gauss_legendre(order)
        def batch(p,rows):
            predictions = jax.lax.map(lambda row:child.integral(tensor,profile,p,row[0],rule,**constants),rows)
            return Prediction(*(jnp.swapaxes(v,0,1) for v in predictions))
        return jax.jit(batch)
    fine,coarse = batch_kernel(2*numerics.order),batch_kernel(numerics.order)
    return CompiledTensorTotal(algorithm,configuration,spec['reference_profile'],interaction,OBSERVABLE,
        ('energy_GeV',),measure,keys,selected,jax.jit(lambda p,x:fine(p,x).total),
        jax.jit(lambda p,x:coarse(p,x).total),numerics,fine,coarse,role)


def compile_susav2_qe_total(spec, *, interaction, measure, numerics=None, free_parameters=None):
    return _compile(spec,interaction=interaction,measure=measure,numerics=numerics,free_parameters=free_parameters,qe=True)


def compile_susav2_mec_total(spec, *, interaction, measure, numerics=None, free_parameters=None):
    return _compile(spec,interaction=interaction,measure=measure,numerics=numerics,free_parameters=free_parameters,qe=False)


def consumer_identity(key):
    """Verified baseline native consumer identities; equal values are irrelevant."""
    if key == 'EM-Q2-min':return ('CommonParam','Kinematics',key)
    if key == 'NSV-Q3Max':return ('genie::MECXSec','Default',key)
    if key in ('FermiMomentumTable::SuSA::p@Pdg=1000060120','FermiMomentumTable::SuSA::p@Pdg=1000200400'):return ('FermiMomentumTable','SuSA',key)
    if key in ('RFG-NucRemovalE@Pdg=1000060120','RFG-NucRemovalE@Pdg=1000180400'):return ('CommonParam','FermiGas',key)
    if key == 'QEL-EM-XSecScale':return ('genie::SuSAv2QELPXSec','SuSAv2',key)
    if key == 'MEC-EM-XSecScale':return ('genie::SuSAv2MECPXSec','Default',key)
    raise ValueError('Unknown selected native XML consumer')


def compile_qe_mec_subset(components, *, free_parameters=None):
    """Three required physical rows, weights one; no complete-tune inference."""
    _exact(components,REQUIRED_COMPONENTS,'Required QE+MEC subset')
    for name in REQUIRED_COMPONENTS:
        model=components[name]
        if not isinstance(model,CompiledTensorTotal) or model.component_role != name:
            raise ValueError('Selected total-domain component role mismatch: '+name)
    bindings = {name:{key:consumer_identity(key) for key in model.parameter_names} for name,model in components.items()}
    result = compile_checked_sum(components,required_components=REQUIRED_COMPONENTS,
                                 parameter_bindings=bindings,free_parameters=free_parameters)
    return replace(result,operator=replace(result.operator,measure=SUBSET_MEASURE))


def bind_subset_parameters(model, component_parameters):
    """Assemble one shared vector, rejecting inconsistent shared declarations."""
    _exact(component_parameters,model.labels,'Component parameters')
    result={}
    for label,child,binding in zip(model.labels,model.components,model.bindings):
        p=component_parameters[label];_exact(p,child.parameter_names,'Child parameter closure')
        for key,identity in binding.items():
            value=p[key]
            if identity in result and result[identity] != value:
                raise ValueError('Conflicting values for shared native consumer: '+repr(identity))
            result[identity]=value
    return result
