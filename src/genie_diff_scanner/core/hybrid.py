"""Compile a resolved native hybrid child under its actual output measure."""
from dataclasses import dataclass, replace

from .compiled import CompiledModel, compile_model
from .contracts import Current, Interaction
from ..models.native_dispatch import HybridDispatch


@dataclass(frozen=True)
class CompiledHybrid(CompiledModel):
    child: CompiledModel | None = None

    @property
    def requires_checked_composition(self):
        return getattr(self.child, 'requires_checked_composition', False)

    @property
    def checks_gradient_status_in_operator(self):
        return getattr(self.child, 'checks_gradient_status_in_operator', False)

    @property
    def parameter_registry(self):
        return getattr(self.child, 'parameter_registry', ())

    @property
    def inactive_parameters(self):
        return getattr(self.child, 'inactive_parameters', ())

    def _prediction(self, parameters, points):
        return self.child._prediction(parameters, points)

    def _selected(self, parameters, points):
        return self.child._selected(parameters, points)

    def jacobian(self, parameters, points):
        return self.child.jacobian(parameters, points)

    def jvp(self, parameters, points, direction):
        return self.child.jvp(parameters, points, direction)

    def vjp(self, parameters, points, cotangent):
        return self.child.vjp(parameters, points, cotangent)

    def __getattr__(self, name):
        if name == 'raw_prediction':
            return getattr(self.child, name)
        raise AttributeError(name)


def _qe_channel(interaction):
    """Exact native string for the ordinary typed QE lepton/nucleon route."""
    if interaction.process != 'QEL' or interaction.current not in (Current.CC, Current.NC, Current.EM):
        return None
    if interaction.hit_pdg not in (2212, 2112) or interaction.target.kind == 'electron':
        raise ValueError('Hybrid QE route needs an explicit initial nucleon')
    target = interaction.target
    # Native valid free targets are encoded as the corresponding A=1 ion.
    ion = target.pdg if target.kind == 'nucleus' else 1000000000 + 10000*target.Z + 10*target.A
    current = {Current.CC: 'Weak[CC]', Current.NC: 'Weak[NC]', Current.EM: 'EM'}[interaction.current]
    return f'nu:{interaction.probe_pdg};tgt:{ion};N:{interaction.hit_pdg};proc:{current},QES;'


def compile_hybrid(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None, ancestors=()):
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'ownership', 'default_identity', 'routes', 'children'}
    if set(spec) != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1 or spec['assets']:
        raise ValueError('Exact version-1 hybrid manifest required; assets belong to selected children')
    if not isinstance(interaction, Interaction) or not interaction.native_channel:
        raise ValueError('Hybrid requires exact native Interaction.AsString in native_channel')
    actual_factory_qe = spec['ownership'] == 'factory' and spec['configuration'].endswith('-QEL')
    qe_channel = _qe_channel(interaction) if actual_factory_qe else None
    if qe_channel is not None and not interaction.native_channel.startswith(qe_channel):
        raise ValueError('Native Hybrid QE key is inconsistent with the typed ordinary interaction')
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
    child_observable = row['observables'][observable]
    if route.measure == 'kPSQ2fE' and row['manifest']['algorithm'] == 'genie::LwlynSmithQELCCPXSec':
        native_q2 = ('legacy_qel_fixed_state_dSigma_dQ2' if interaction.target.kind == 'nucleus' else
                     'native_legacy_dSigma_dQ2')
        if child_observable != native_q2:
            raise ValueError('Forced native LS Q² uses its historical XSec contraction')
    if (integral and row['manifest']['algorithm'] == 'genie::LwlynSmithQELCCPXSec'
            and child_observable == 'support_split_total'):
        raise ValueError('Native Hybrid Integral delegates to the configured LS integrator; the support-split COM profile is diagnostic')
    if dict(spec['parameters']) != dict(row['manifest']['parameters']):
        raise ValueError('Hybrid parameter manifest must exactly bind the selected child defaults')
    nested = row['manifest']['algorithm'] == spec['algorithm']
    factory = compile_hybrid if nested else compile_model
    nesting = {'ancestors': (*ancestors, id(spec))} if nested else {}
    selected = factory(row['manifest'], interaction=replace(interaction, native_channel=row['native_channel']),
                       observable=child_observable, numerics=numerics,
                       free_parameters=free_parameters, asset_root=asset_root, **nesting)
    if not isinstance(selected, CompiledModel):
        raise TypeError('Hybrid needs a checked scalar child model')
    if route.measure == 'kPSQ2fE' and (selected.measure.kind != 'density' or selected.measure.coordinates != ('Q2',)):
        raise ValueError('Selected child failed the native forced-Q² measure contract')
    measure = selected.measure
    if integral and measure.kind != 'total':
        native_rectangle = (selected.algorithm == 'genie::SuSAv2QELPXSec' and
                            child_observable == 'native_MECXSec_domain_projection' and
                            measure.kind == 'integral' and not measure.coordinates)
        if not native_rectangle:
            raise ValueError('Native Hybrid Integral must delegate to an explicit child total')
        measure = replace(measure, kind='total')
    return CompiledHybrid(spec['algorithm'], spec['configuration'], spec['reference_profile'],
                          interaction, observable, selected.point_coordinates, measure,
                          selected.parameter_names, selected.free_parameters, selected.kernel,
                          selected.coarse_kernel, selected.numerics, selected,
                          parameter_validator=selected.parameter_validator)
