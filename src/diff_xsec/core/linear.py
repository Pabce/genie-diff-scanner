"""Checked native ordered linear combinations of resolved child predictions."""
from dataclasses import dataclass, replace
import math

import jax
import jax.numpy as jnp

from .checked_composition import _checked_gradient
from .compiled import CompiledModel, Numerics, compile_model
from .contracts import Interaction, Parameter, Prediction, Status
from .prediction_adapter import valid_status
from ..models.native_dispatch import linear_coefficients


# Each source XSec starts with its own inherited ValidKinematics check.
# Only common point recipes that preserve this gate may delegate the
# wrapper's redundant external ValidKinematics call to the child.
_VALIDATED_NATIVE_DENSITIES = {
    ('genie::ReinSehgalRESPXSec', 'd2Sigma_dW_dQ2'),
    ('genie::BergerSehgalRESPXSec2014', 'd2Sigma_dW_dQ2'),
    ('genie::KuzminLyubushkinNaumovRESPXSec2014', 'd2Sigma_dW_dQ2'),
    ('genie::LwlynSmithQELCCPXSec', 'fixed_state_d2Sigma_dcostheta_star_dphi_star'),
    ('genie::NievesQELCCPXSec', 'fixed_state_d2Sigma_dcostheta_star_dphi_star'),
}


def _as_child_row(prediction, child, points):
    shape = len(child.component_labels), len(points)
    if not isinstance(prediction, Prediction) or any(jnp.shape(v) != shape for v in prediction):
        raise ValueError('Native linear child prediction shape differs from its component identities')
    if shape[0] == 1:
        return prediction
    value = prediction.total
    good = jnp.isfinite(value)
    failure = jnp.max(prediction.value_status, axis=0)
    status = jnp.where(good, jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK),
                       jnp.where(valid_status(failure), Status.INVALID_INPUT, failure))
    gradients = prediction.gradient_status
    # A strong child failure must survive even alongside a pending status.
    strong = jnp.max(jnp.where(gradients == Status.UNQUALIFIED, Status.OK, gradients), axis=0)
    pending = jnp.any(gradients == Status.UNQUALIFIED, axis=0)
    gradient = jnp.where(good & valid_status(strong) & pending, Status.UNQUALIFIED,
                         jnp.where(good, strong, status))
    return Prediction(value[None, :], status[None, :], gradient[None, :],
                      jnp.sum(prediction.errors, axis=0, keepdims=True))


def _held_states(spec):
    if spec['algorithm'] == 'genie::XSecLinearCombinations':
        return tuple(state for child in spec['children'] for state in _held_states(child['manifest']))
    kinematics = ('initial_mass', 'final_mass', 'lepton_mass', 'q2_min')
    raw = dict(spec['fixed_state'])
    raw['momentum'] = tuple(raw['momentum'])
    return ((raw, spec['selectors']['binding_mode'], tuple(spec['constants'][key] for key in kinematics)),)


@dataclass(frozen=True)
class CompiledLinearCombination(CompiledModel):
    requires_checked_composition = True
    checks_gradient_status_in_operator = True
    children: tuple = ()
    child_bindings: tuple = ()
    labels: tuple = ()
    coefficient_keys: tuple = ()
    normalise: bool = False
    parameter_registry: tuple = ()

    @property
    def component_labels(self):
        return self.labels

    @property
    def inactive_parameters(self):
        return tuple(name for name, leaf in zip(self.parameter_names, self.parameter_registry, strict=True)
                     if leaf.activity == 'inactive')

    def _coefficients(self, p):
        values = jnp.asarray([p[k] for k in self.coefficient_keys], dtype=jnp.float64)
        return linear_coefficients(values, normalise=self.normalise)

    def _child_inputs(self, p):
        return tuple({local: p[global_key] for local, global_key in binding} for binding in self.child_bindings)

    def _predictions(self, p, x):
        return tuple(_as_child_row(child.evaluate(local, x), child, x)
                     for child, local in zip(self.children, self._child_inputs(p)))

    def _weighted(self, raw, coefficients, valid):
        values, statuses, gradients, errors = (jnp.concatenate(rows, axis=0) for rows in zip(*raw))
        raw_ok = valid_status(statuses) & jnp.isfinite(values) & ((statuses != Status.PHYSICAL_ZERO) | (values == 0))
        values = values * coefficients[:, None]
        good = valid & raw_ok & jnp.isfinite(values)
        statuses = jnp.where(valid & ~valid_status(statuses), statuses,
                             jnp.where(good, jnp.where(values == 0, Status.PHYSICAL_ZERO, Status.OK), Status.INVALID_INPUT))
        gradients = jnp.where(good, gradients, statuses)
        return Prediction(jnp.where(valid, values, jnp.nan), statuses, gradients, jnp.abs(coefficients[:, None]) * errors)

    def _selected_children(self, p, x, raw):
        positions = {key: i for i, key in enumerate(self.free_parameters)}
        for child, binding, local, prediction in zip(self.children, self.child_bindings, self._child_inputs(p), raw):
            indexed = [(key, positions[global_key]) for key, global_key in binding if global_key in positions
                       and key in child.free_parameters]
            names = tuple(key for key, _ in indexed)
            if names != child.free_parameters:
                child = replace(child, free_parameters=names)
                prediction = _as_child_row(child.evaluate(local, x), child, x)
            indices = jnp.asarray([index for _, index in indexed], dtype=jnp.int32)
            yield child, local, indices, prediction

    def _prediction(self, parameters, points):
        raw = self._predictions(parameters, points)
        children = self._selected_children(parameters, points, raw)
        selected = tuple(prediction for _, _, _, prediction in children)
        return self._weighted(selected, *self._coefficients(parameters))

    def _operator_inputs(self, parameters, points):
        p, x = self._validate(parameters, points)
        raw = self._predictions(p, x)
        weights, valid = self._coefficients(p)
        total = self._weighted(raw, weights, valid).total
        if not bool(jnp.all(jnp.isfinite(total))):
            raise ValueError('Derivative unavailable for a required native linear child')
        children = []
        for child, local, indices, prediction in self._selected_children(p, x, raw):
            if not bool(jnp.all(jnp.isfinite(prediction.total))):
                raise ValueError('Derivative unavailable for a required native linear child')
            pending = _checked_gradient(child, prediction.gradient_status)
            children.append((child, local, indices, pending))
        child_values = jnp.concatenate([result.values for result in raw], axis=0)
        vector = jnp.asarray([p[key] for key in self.free_parameters], dtype=jnp.float64)

        def coefficient_function(v):
            return self._coefficients({**p, **dict(zip(self.free_parameters, v))})[0]

        return x, total, weights, child_values, children, coefficient_function, vector

    def jacobian(self, parameters, points):
        x, _, weights, values, children, coef, vector = self._operator_inputs(parameters, points)
        result = values.T @ jax.jacfwd(coef)(vector)
        for weight, (child, p, indices, pending) in zip(weights, children):
            if indices.size or pending:
                result = result.at[:, indices].add(weight * child.jacobian(p, x))
        return self._checked_derivative(result, None)

    def jvp(self, parameters, points, direction):
        x, total, weights, values, children, coef, vector = self._operator_inputs(parameters, points)
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != vector.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        _, weight_tangent = jax.jvp(coef, (vector,), (direction,))
        result = weight_tangent @ values
        for weight, (child, p, indices, pending) in zip(weights, children):
            if indices.size or pending:
                result += weight * child.jvp(p, x, direction[indices])[1]
        return total, self._checked_derivative(result, None)

    def vjp(self, parameters, points, cotangent):
        x, total, weights, values, children, coef, vector = self._operator_inputs(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != total.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        result, = jax.vjp(coef, vector)[1](values @ cotangent)
        for weight, (child, p, indices, pending) in zip(weights, children):
            if indices.size or pending:
                # Check the unweighted child first, even when its coefficient is zero.
                result = result.at[indices].add(weight * child.vjp(p, x, cotangent)[1])
        return total, self._checked_derivative(result, None)


def compile_linear(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None, ancestors=()):
    if spec.get('source_recipe') == 'fresh-shared-BWNorm':
        from .res_linear_fresh import compile_res_linear_fresh
        return compile_res_linear_fresh(spec, interaction=interaction, observable=observable, numerics=numerics,
                                        free_parameters=free_parameters, asset_root=asset_root)
    fields = {'schema_version', 'algorithm', 'configuration', 'reference_profile', 'parameters',
              'assets', 'children', 'normalise'}
    if (set(spec) != fields or type(spec['schema_version']) is not int or spec['schema_version'] != 1 or spec['assets'] or
            type(spec['normalise']) is not bool or not isinstance(spec['reference_profile'], str) or not spec['reference_profile'].strip()):
        raise ValueError('Exact resolved native linear manifest required; assets belong to children')
    if not isinstance(interaction, Interaction):
        raise TypeError('Typed Interaction required')
    integral = observable == 'total'
    if id(spec) in ancestors:
        raise ValueError('Cyclic native linear manifest')
    child_numerics = numerics
    numerics = Numerics() if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    if not spec['children']:
        raise NotImplementedError('Empty native coefficient list has no declared common child measure')
    p0 = spec['parameters']
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in p0.values()):
        raise ValueError('Finite scalar XML defaults required')
    labels, children, bindings, coefficient_keys = [], [], [], []
    active, registry, owners = set(), {}, {}
    owner = 'genie::XSecLinearCombinations/'+spec['configuration']
    for i, row in enumerate(spec['children']):
        if set(row) != {'manifest', 'observable', 'native_channel', 'bindings'}:
            raise ValueError('Exact child model, measure, channel and resolved parameter binding required')
        manifest = row['manifest']
        recipe = (manifest['algorithm'], row['observable'])
        nested = recipe[0] == spec['algorithm']
        if not integral and (row['observable'] != observable or (not nested and recipe not in _VALIDATED_NATIVE_DENSITIES)):
            raise NotImplementedError('Native linear density requires a source-verified child ValidKinematics recipe')
        factory = compile_linear if nested else compile_model
        nesting = {'ancestors': (*ancestors, id(spec))} if nested else {}
        child = factory(manifest, interaction=replace(interaction, native_channel=row['native_channel']),
                        observable=row['observable'], numerics=child_numerics, asset_root=asset_root, **nesting)
        kinds = ('total', 'integral') if integral else ('density',)
        if not isinstance(child, CompiledModel) or child.measure.kind not in kinds:
            raise ValueError('Native linear wrapper requires a matching compiled child measure')
        binding = dict(row['bindings'])
        if set(binding) != set(child.parameter_names) or any(not isinstance(key, str) for key in binding.values()):
            raise ValueError('Every native linear child leaf needs a scalar global identity')
        if any(k not in p0 or p0[k] != row['manifest']['parameters'][local] for local, k in binding.items()):
            raise ValueError('Resolved native child defaults disagree with wrapper parameter values')
        entries = tuple(getattr(child, 'parameter_registry', ()))
        if len(entries) != len(child.parameter_names):
            raise ValueError('Native linear children require complete resolved parameter consumer identities')
        for local, leaf in zip(child.parameter_names, entries):
            key = binding[local]
            previous = registry.setdefault(key, leaf)
            if previous.identity != leaf.identity:
                raise ValueError('Same global XML name binds distinct native consumers')
            if owners.setdefault(leaf.identity, key) != key:
                raise ValueError('One resolved native consumer identity must retain one scalar binding')
        active.update(binding[k] for k in child.free_parameters)
        coefficient = f'LinearCoefficients-{i}'
        if coefficient in registry or coefficient in binding.values():
            raise ValueError('Coefficient key collides with child input')
        registry[coefficient] = Parameter(owner, owner, coefficient, activity='active', units='1', element=i)
        active.add(coefficient)
        coefficient_keys.append(coefficient)
        labels.append(f'CrossSection-{i}')
        children.append(child)
        bindings.append(tuple(binding.items()))
    if set(p0) != set(registry):
        raise ValueError('Exact native linear XML defaults and coefficients required')
    anchor = children[0]
    domain = lambda m: (m.point_coordinates, m.measure.kind, m.measure.coordinates, m.measure.units, m.measure.normalization)
    if any(domain(child) != domain(anchor) for child in children):
        raise ValueError('Native linear child coordinate and measure mismatch')
    if observable == 'fixed_state_d2Sigma_dcostheta_star_dphi_star':
        states = _held_states(spec)
        if any(state != states[0] for state in states):
            raise ValueError('Native linear COM children must evaluate the same held interaction')
    names = tuple(p0)
    selected = tuple(k for k in names if k in active) if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= active:
        raise ValueError('Select unique active native linear coordinates')

    def raw(p, x):
        coefficients, valid = linear_coefficients(jnp.asarray([p[k] for k in coefficient_keys]), normalise=spec['normalise'])
        values = [model.kernel({key: p[name] for key, name in binding}, x) for model, binding in zip(children, bindings)]
        return jnp.where(valid, coefficients @ jnp.stack(values), jnp.nan)

    return CompiledLinearCombination(spec['algorithm'], spec['configuration'], spec['reference_profile'], interaction,
        observable, anchor.point_coordinates, anchor.measure, names, selected, raw, None, numerics,
        tuple(children), tuple(bindings), tuple(labels), tuple(coefficient_keys), spec['normalise'],
        tuple(replace(registry[k], activity='active') if k in active else registry[k] for k in names))
