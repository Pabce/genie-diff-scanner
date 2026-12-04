"""Common checked adapter for the deterministic NewQELXSec LocalFGM expectation."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .checked_composition import _checked_gradient
from .compiled import CompiledModel, Numerics
from .contracts import Current, Interaction, Parameter, Prediction, Status
from .prediction_adapter import valid_status
from ..models import free_weak, nuclear_general, nuclear_local_mb, nuclear_qel_com, nuclear_qel_local, nuclear_radial
from ..models import nuclear_qel_total, nuclear_qel_total_operators
from ..models.nuclear_qel_radial_checked import Rule


OBSERVABLE = 'new_qel_localfgm_expectation'
_NUCLEAR = {
    'LFG-MomentumMax': ('pmax', 'genie::LocalFGM/Default', 'GeV'),
    'LFG-MomentumCutOff': ('cutoff', 'genie::LocalFGM/Default', 'GeV'),
    'SRC-Fraction': ('src_fraction', 'genie::LocalFGM/Default', '1'),
    'NUCL-R0': ('r0', 'genie::VertexGenerator/Default', 'fm'),
    'IntegralNuclearInfluenceCutoffEnergy': ('influence_cutoff', 'genie::LwlynSmithQELCCPXSec/Dipole', 'GeV'),
}

_MB = {
    'SRC-Ermv-C': ('mb_center', 'genie::LocalFGM/Default', 'GeV'),
    'SRC-Ermv-sigma': ('mb_sigma', 'genie::LocalFGM/Default', 'GeV'),
}
_REMOVAL_PREFIX = 'RFG-NucRemovalE@Pdg='


def _selected_removal_key(candidates, target):
    if not isinstance(candidates, (list, tuple)):
        raise ValueError('Explicit native removal registry candidates required')
    resolved = []
    for key in candidates:
        if not isinstance(key, str) or not key.startswith(_REMOVAL_PREFIX):
            raise ValueError('Expected actual native removal registry keys')
        text = key.removeprefix(_REMOVAL_PREFIX)
        if not text.isdecimal() or str(int(text)) != text:
            raise ValueError('Canonical native ion PDG removal key required')
        pdg = int(text)
        a, z = pdg//10%1000, pdg//10000%1000
        if pdg != 1000000000+10000*z+10*a or z != target.Z or not 0 < z < 140 or not z <= a < 3*z:
            raise ValueError('Removal candidate lies outside the native same-charge registry scan')
        resolved.append((a, key))
    if len(set(resolved)) != len(resolved):
        raise ValueError('Explicit unique same-charge winning registry candidates required')
    return min(resolved)[1] if resolved else None


@dataclass(frozen=True)
class CompiledLocalFGM(CompiledModel):
    requires_checked_composition = True
    checks_gradient_status_in_operator = True
    prediction_kernel: object = None
    coordinate_check: object = None
    parameter_registry: tuple = ()
    removal_key: str | None = None
    topology_check: object = None
    removal_source: str = ''

    @property
    def inactive_parameters(self):
        return tuple(name for name, identity in zip(self.parameter_names, self.parameter_registry, strict=True)
                     if identity.activity == 'inactive')

    def _prediction(self, parameters, points):
        result, flags = self.prediction_kernel(parameters, points)
        name = 'IntegralNuclearInfluenceCutoffEnergy'
        cutoff_tie = (name in self.free_parameters) & (points[:, 0] == parameters[name])
        removal_tie = (parameters[self.removal_key] == 0 if self.removal_key in self.free_parameters else False)
        selected_tie = self.topology_check(parameters, points, flags, self.free_parameters)
        tie = (cutoff_tie | removal_tie | selected_tie)[None, :] & valid_status(result.value_status)
        gradient = result.gradient_status
        flagged = (gradient == Status.UNDEFINED_DERIVATIVE) & (flags != 0)[None, :]
        gradient = jnp.where(flagged & ~tie, Status.UNQUALIFIED, gradient)
        if not self.free_parameters:
            gradient = jnp.where(gradient == Status.UNQUALIFIED, result.value_status, gradient)
        return result._replace(gradient_status=jnp.where(tie, Status.UNDEFINED_DERIVATIVE, gradient))

    def _checked_columns(self, parameters, points):
        p, x = self._validate(parameters, points)
        prediction = self._prediction(p, x)
        if not bool(jnp.all(jnp.isfinite(prediction.total))):
            raise ValueError('Derivative unavailable for a required LocalFGM prediction')
        _checked_gradient(self, prediction.gradient_status)
        if not self.free_parameters:
            return prediction.total, jnp.zeros((x.shape[0], 0), dtype=jnp.float64)
        values, columns = [], []
        for row in x:
            checked = self.coordinate_check(p, row, self.free_parameters)
            if (not bool(jnp.all(jnp.isfinite(checked.prediction.total))) or
                    not bool(jnp.all(checked.status == Status.OK))):
                raise ValueError('Derivative unavailable for a required LocalFGM prediction or selected column')
            values.append(checked.prediction.total)
            columns.append(checked.derivative)
        return jnp.asarray(values), self._checked_derivative(jnp.stack(columns), None)

    def jacobian(self, parameters, points):
        return self._checked_columns(parameters, points)[1]

    def jvp(self, parameters, points, direction):
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value, columns = self._checked_columns(parameters, points)
        return value, self._checked_derivative(columns @ direction, None)

    def vjp(self, parameters, points, cotangent):
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != (len(points),) or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        value, columns = self._checked_columns(parameters, points)
        return value, self._checked_derivative(cotangent @ columns, None)


def compile_local_fgm(spec, *, interaction, observable, numerics=None, free_parameters=None):
    if not jax.config.x64_enabled:
        raise ValueError('Compiled LocalFGM requires JAX x64')
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters', 'assets', 'medium',
              'selectors', 'removal_key', 'removal_candidates', 'coarse_rule', 'fine_rule'}
    if (set(spec) - {'mb_orders'} != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1 or spec['assets'] or
            not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip()):
        raise ValueError('Exact version-1 standalone LocalFGM manifest required')
    if spec['configuration'] != 'Dipole' or observable != OBSERVABLE:
        raise NotImplementedError('Explicit Dipole/BBA07 LocalFGM owning expectation required')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    target, probe = interaction.target, interaction.probe_pdg
    if (target.kind != 'nucleus' or target.A <= 2 or interaction.current != Current.CC or interaction.process != 'QEL' or
            abs(probe) not in (12, 14, 16) or interaction.hit_pdg != (2112 if probe > 0 else 2212)):
        raise NotImplementedError('LocalFGM profile requires explicit supported nuclear CCQE hit')
    options = dict(spec['selectors'])
    if options.get('average_over_nucleons') is not True:
        raise NotImplementedError('The averaged LocalFGM compiler requires the explicit native averaging selector')
    expected = {'XSec-Integrator': 'genie::NewQELXSec/Default', 'NuclearModel': 'genie::LocalFGM/Default',
                'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
                'average_over_nucleons': True}
    if any(options.pop(key, None) != value for key, value in expected.items()):
        raise NotImplementedError('Explicit named owning integrator, LocalFGM, and Dipole/BBA07 selectors required')
    static = {'nbins', 'vertex_method', 'momentum_dependent', 'force_positive', 'use_maxwell_boltzmann',
              'binding_mode', 'do_pauli', 'momentum_partition'}
    if set(options) != static or any(type(options[k]) is not bool for k in (
            'momentum_dependent', 'force_positive', 'use_maxwell_boltzmann', 'do_pauli')):
        raise ValueError('Explicit discrete LocalFGM sampling and quadrature policy required')
    nuclear = nuclear_general.Target(target.A, target.Z, interaction.hit_pdg == 2112)
    removal = spec['removal_key']
    if removal != _selected_removal_key(spec['removal_candidates'], target):
        raise ValueError('Removal coordinate must name the first actual same-charge registry match')
    fallback = None
    removal_source = removal
    if removal is None:
        fallback, removal_source = nuclear_general.resolve_removal_energy({}, nuclear)
    mb_enabled = options['use_maxwell_boltzmann'] and not options['force_positive']
    constant_replacement = (mb_enabled and not options['momentum_dependent'] and
                            fallback is not None and fallback < 0.)
    mb_active = mb_enabled and (options['momentum_dependent'] or constant_replacement)
    mb_orders = tuple(spec.get('mb_orders', (16, 32)))
    if len(mb_orders) != 2 or any(type(n) is not int or n < 2 for n in mb_orders) or mb_orders[0] >= mb_orders[1]:
        raise ValueError('Explicit increasing coarse/fine Maxwell–Boltzmann quadrature orders required')
    if 'mb_orders' in spec and not mb_active:
        raise ValueError('Maxwell–Boltzmann quadrature is inactive for this selector combination')
    com = nuclear_qel_com.Spec(nuclear, probe, options['binding_mode'], options['do_pauli'])
    radial = nuclear_radial.RadialSpec(nuclear_general.HistogramSpec(options['nbins']), options['vertex_method'],
                                     options['momentum_dependent'], options['force_positive'])
    profile = nuclear_qel_total.Spec(com, radial, True, options['use_maxwell_boltzmann'], options['momentum_partition'])
    constants = dict(spec['medium'])
    if set(constants) != set(nuclear_qel_local.Medium._fields) or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                                                                    for v in constants.values()):
        raise ValueError('Explicit finite positive medium and conversion constants required')
    medium = nuclear_qel_local.Medium(**constants)
    coarse, fine = (Rule(**spec[k]) for k in ('coarse_rule', 'fine_rule'))
    if (coarse == fine and not mb_active) or any(a > b for a, b in zip(coarse.counts, fine.counts)):
        raise ValueError('Fine LocalFGM rule must increase at least one count')
    numerics = Numerics(order=coarse.angular, relative_tolerance=3e-7) if numerics is None else numerics
    if not isinstance(numerics, Numerics) or numerics.order != coarse.angular:
        raise ValueError('Numerics order must name the declared coarse angular rule')
    ff = free_weak.cc_parameter_keys()
    controls = dict(_NUCLEAR)
    if removal is not None:
        controls[removal] = ('removal', 'genie::LocalFGM/Default', 'GeV')
    p0 = spec['parameters']
    mb_supplied = set(p0) & _MB.keys()
    if (mb_active or mb_supplied) and mb_supplied != _MB.keys():
        raise ValueError('Supply both resolved Maxwell–Boltzmann controls on an active branch')
    if mb_supplied:
        controls.update(_MB)
    if set(p0) != set(ff) | set(controls) or any(type(v) not in (int, float) or not math.isfinite(v) for v in p0.values()):
        raise ValueError('Complete finite named form-factor and nuclear XML controls required')
    def validate_parameters(parameters):
        nuclear_general.validate_local_sampler_configuration(
            parameters['SRC-Fraction'], parameters.get('SRC-Ermv-sigma', .100))

    validate_parameters(p0)
    if type(options['nbins']) is not int or radial.histogram != nuclear_general.HistogramSpec.at(p0['LFG-MomentumMax']):
        raise ValueError('Declared histogram count differs from the native nominal momentum topology')
    names = tuple(p0)
    active = tuple(key for key in names if mb_active or key not in _MB)
    selected = active if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(active):
        raise ValueError('Select unique active LocalFGM XML coordinates')

    def arguments(p, row):
        form = {k: p[k] for k in ff}
        local = nuclear_general.LocalParameters(p['LFG-MomentumMax'], p['LFG-MomentumCutOff'], p['SRC-Fraction'])
        offset = fallback if removal is None else jnp.maximum(p[removal], 0.)
        radius = nuclear_radial.RadialParameters(p['NUCL-R0'], offset)
        return form, local, radius, medium, profile, row[0], p['IntegralNuclearInfluenceCutoffEnergy']

    def mb_arguments(p):
        mb = (nuclear_local_mb.Parameters(p['SRC-Ermv-C'], p['SRC-Ermv-sigma'])
              if mb_supplied else None)
        return {'maxwell_boltzmann': mb, 'mb_orders': mb_orders}

    @jax.jit
    def prediction(p, points):
        def point(row):
            return nuclear_qel_total.predict(*arguments(p, row), coarse=coarse, fine=fine,
                                             rtol=numerics.relative_tolerance, atol=numerics.absolute_tolerance,
                                             _mark_switch=False, _boundary_details=True, **mb_arguments(p))
        result, flags = jax.lax.map(point, points)
        return Prediction(*(jnp.swapaxes(value, 0, 1) for value in result)), flags

    def topology(p, points, flags, selected):
        ordinary = points[:, 0] <= p['IntegralNuclearInfluenceCutoffEnergy']
        affected = jnp.zeros_like(flags, dtype=bool)
        for key in selected:
            internal = controls[key][0] if key in controls else key
            participates = p[removal] >= 0 if key == removal else True
            affected |= participates & nuclear_qel_total.boundary_affects(
                flags, internal, profile, ordinary, constant_replacement=constant_replacement)
        return affected

    def check(p, row, selected):
        clamped = removal in selected and float(p[removal]) < 0
        tested = tuple(key for key in selected if not clamped or key != removal)
        internal = tuple(controls[k][0] if k in controls else k for k in tested)
        result = nuclear_qel_total_operators.checked_jacobian(*arguments(p, row), coarse=coarse, fine=fine,
            names=internal, value_rtol=numerics.relative_tolerance, value_atol=numerics.absolute_tolerance,
            **mb_arguments(p))
        if clamped:
            index = selected.index(removal)
            result = result._replace(names=result.names[:index]+('removal',)+result.names[index:],
                                     derivative=jnp.insert(result.derivative, index, 0.),
                                     errors=jnp.insert(result.errors, index, 0.),
                                     status=jnp.insert(result.status, index, Status.OK))
        return result

    def identity(key):
        if key in controls:
            _, owner, unit = controls[key]
        elif key in ('QEL-Ma', 'QEL-FA0'):
            owner, unit = expected['AxialFormFactorModel'], 'GeV' if key == 'QEL-Ma' else '1'
        elif key in ('CabibboAngle', 'QEL-CC-XSecScale'):
            owner, unit = spec['algorithm']+'/Dipole', 'radians' if key == 'CabibboAngle' else '1'
        else:
            owner, unit = expected['ElasticFormFactorsModel'], '1'
        return Parameter(owner, 'resolved XML', key, activity='active' if key in active else 'inactive', units=unit)

    return CompiledLocalFGM(spec['algorithm'], spec['configuration'], spec['reference_profile'], interaction,
                            observable, ('energy_GeV',), nuclear_qel_total.MEASURE, names, selected,
                            lambda p, x: prediction(p, x)[0].total, None, numerics,
                            prediction, check, tuple(map(identity, names)), removal, topology, removal_source,
                            parameter_validator=validate_parameters)
