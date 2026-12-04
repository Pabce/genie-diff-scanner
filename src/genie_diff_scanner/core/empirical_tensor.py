"""Checked normal empirical CC/EM rate from the required live QE children."""
from dataclasses import dataclass, replace
import math

import jax.numpy as jnp

from .compiled import Numerics
from .contracts import Current, Interaction, Measure, Parameter, Status
from .linear import CompiledLinearCombination
from .prediction_adapter import valid_status
from .tensor_qe_rectangle import compile_qe_rectangle
from ..models import mec_empirical


OBSERVABLE = 'normal_susav2_tensor_total'


@dataclass(frozen=True)
class CompiledEmpiricalTensor(CompiledLinearCombination):
    cluster: str = ''
    species_weights: tuple[float, ...] = ()

    def _coefficients(self, p):
        rate = mec_empirical.rate_factor({key: p[key] for key in self.coefficient_keys},
            target=self.interaction.target, probe=self.interaction.probe_pdg,
            current=self.interaction.current, cluster=self.cluster)
        return rate.value*jnp.asarray(self.species_weights), valid_status(rate.value_status)


def compile_empirical_tensor(spec, *, interaction, numerics=None, free_parameters=None, asset_root=None):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'selectors', 'qe_children'}
    if (set(spec) != fields or spec['assets'] or type(spec['schema_version']) is not int or spec['schema_version'] != 1
            or spec['configuration'] != 'Default' or not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip()):
        raise ValueError('Exact resolved normal empirical tensor manifest required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe, current = interaction.target, interaction.probe_pdg, interaction.current
    if interaction.process != 'MEC' or target.kind != 'nucleus' or current not in (Current.CC, Current.EM):
        raise NotImplementedError('Normal CC/EM selected tensor-child contract required')
    cluster = next((name for name, code in mec_empirical.CLUSTERS.items() if code == interaction.hit_pdg), None)
    if cluster is None:
        raise ValueError('Explicit native pair species required')
    selected_key = 'XSecModel-QEL-'+current.value
    expected = {selected_key: 'genie::HybridXSecAlgorithm/SuSAv2-QEL',
                'HybridDefaultXSecAlg': 'genie::SuSAv2QELPXSec/SuSAv2', 'IntegrateForReweighting': False}
    if dict(spec['selectors']) != expected or spec['selectors']['IntegrateForReweighting'] is not False:
        raise ValueError('Resolved native Hybrid/SuSAv2-QEL default branch required')
    required = (2212, 2112) if current == Current.EM else (2112 if probe > 0 else 2212,)
    if len(spec['qe_children']) != len(required):
        raise ValueError('Every required QE child and species asset must be explicit')
    parent = tuple(sorted(mec_empirical.rate_keys(current)))
    nominal = spec['parameters']
    owner = spec['algorithm']+'/'+spec['configuration']
    registry = {key: Parameter(owner, 'resolved XML', key, activity='active', units='1') for key in parent}
    active = set(parent)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in nominal.values()):
        raise ValueError('Finite resolved parent/child scalar controls required')
    children, labels, bindings = [], [], []
    numerics = Numerics(order=4, relative_tolerance=3e-6) if numerics is None else numerics
    species_weights = (target.Z/target.A, (target.A-target.Z)/target.A) if current == Current.EM else (1.,)
    for hit, entry in zip(required, spec['qe_children'], strict=True):
        child = compile_qe_rectangle(entry, interaction=replace(interaction, process='QEL', hit_pdg=hit, native_channel=None),
                                     numerics=numerics, asset_root=asset_root)
        for key, identity in zip(child.parameter_names, child.parameter_registry, strict=True):
            if key in parent or nominal.get(key) != entry['parameters'][key] or registry.setdefault(key, identity).identity != identity.identity:
                raise ValueError('Shared resolved QE input and actual consumer identity required')
        active.update(child.free_parameters)
        bindings.append(tuple((key, key) for key in child.parameter_names))
        children.append(child)
        labels.append('qe_proton' if hit == 2212 else 'qe_neutron')
    if set(nominal) != set(registry):
        raise ValueError('Complete normal parent and resolved child controls required')
    if len(children) == 2 and (children[0].parameter_names != children[1].parameter_names or
            any(spec['qe_children'][0]['profile'][key] != spec['qe_children'][1]['profile'][key]
                for key in ('kf_target_pdg', 'kf_reference_pdg', 'qvalue_shifter', 'reference_q_value'))):
        raise ValueError('EM requires one shared native QE provider with two species assets')
    names = tuple(nominal)
    selected = tuple(key for key in names if key in active) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= active:
        raise ValueError('Select unique active resolved parent/child controls')

    def raw(p, points):
        rate = mec_empirical.rate_factor({key: p[key] for key in parent}, target=target, probe=probe,
                                         current=current, cluster=cluster)
        values = jnp.stack([child.kernel({k: p[k] for k in child.parameter_names}, points) for child in children])
        return jnp.where(rate.value_status <= Status.PHYSICAL_ZERO, rate.value*(jnp.asarray(species_weights)@values), jnp.nan)

    measure = Measure((), 'GeV^-2', 'per_nucleus', kind='total',
                      support_description='Normal empirical rate from required stationary QE rectangle projections')
    return CompiledEmpiricalTensor(spec['algorithm'], spec['configuration'], spec['reference_profile'], interaction,
        OBSERVABLE, ('energy_GeV',), measure, names, selected, raw, None, numerics, tuple(children), tuple(bindings),
        tuple(labels), parent, False, tuple(registry[key] for key in names), cluster, species_weights)
