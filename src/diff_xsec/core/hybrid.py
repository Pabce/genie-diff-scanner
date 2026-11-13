"""Compile a resolved native hybrid child under its actual output measure."""
from dataclasses import replace

from .compiled import CompiledModel, compile_model
from .contracts import Interaction
from ..models.native_dispatch import HybridDispatch


def compile_hybrid(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None, ancestors=()):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'ownership', 'default_identity', 'routes', 'children'}
    if set(spec) != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1 or spec['assets']:
        raise ValueError('Exact version-1 hybrid manifest required; assets belong to selected children')
    if not isinstance(interaction, Interaction) or not interaction.native_channel:
        raise ValueError('Hybrid requires exact native Interaction.AsString in native_channel')
    if id(spec) in ancestors:
        raise ValueError('Cyclic native hybrid manifest')
    if not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip():
        raise ValueError('Explicit hybrid reference profile required')
    default = None if spec['default_identity'] is None else tuple(spec['default_identity'])
    routing = HybridDispatch({key: tuple(value) for key, value in spec['routes'].items()},
                             default, spec['ownership'])
    children = {}
    for row in spec['children']:
        if set(row) != {'identity', 'manifest', 'observables', 'native_channel'}:
            raise ValueError('Each hybrid child needs its identity, manifest and observable routes')
        identity = tuple(row['identity'])
        child = row['manifest']
        if identity in children or identity[:2] != (child['algorithm'], child['configuration']):
            raise ValueError('Hybrid child identity is ambiguous or differs from its manifest')
        children[identity] = row
    required = set(routing.routes.values()) | ({default} if default is not None else set())
    if set(children) != required:
        raise ValueError('Every resolved hybrid child must have exactly one explicit manifest')

    integral = observable == 'total'
    route = routing.select(interaction.native_channel, observable, integral=integral)
    if route.native_missing_zero:
        raise NotImplementedError('Native hybrid has no resolved route for this exact interaction')
    if route.measure == 'kPSQ2fE' and observable != 'dSigma_dQ2':
        raise ValueError('Native hybrid override forces Q² measure; request dSigma_dQ2 explicitly')
    row = children[route.child_identity]
    if observable not in row['observables']:
        raise NotImplementedError('Selected native child has no declared common observable')
    if dict(spec['parameters']) != dict(row['manifest']['parameters']):
        raise ValueError('Hybrid parameter manifest must exactly bind the selected child defaults')
    nested = row['manifest']['algorithm'] == spec['algorithm']
    factory = compile_hybrid if nested else compile_model
    nesting = {'ancestors': (*ancestors, id(spec))} if nested else {}
    selected = factory(row['manifest'], interaction=replace(interaction, native_channel=row['native_channel']),
                       observable=row['observables'][observable], numerics=numerics,
                       free_parameters=free_parameters, asset_root=asset_root, **nesting)
    if not isinstance(selected, CompiledModel):
        raise TypeError('Hybrid needs a checked scalar child model')
    if route.measure == 'kPSQ2fE' and (selected.measure.kind != 'density' or selected.measure.coordinates != ('Q2',)):
        raise ValueError('Selected child failed the native forced-Q² measure contract')
    if integral and selected.measure.kind != 'total':
        raise ValueError('Native Hybrid Integral must delegate to an explicit child total')
    return replace(selected, algorithm=spec['algorithm'], configuration=spec['configuration'],
                   reference_profile=spec['reference_profile'], interaction=interaction)
