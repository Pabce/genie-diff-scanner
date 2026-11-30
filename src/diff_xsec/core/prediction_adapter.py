"""Common checked interface for kernels that return a scalar Prediction.

The kernel declares value and derivative availability independently. Refinement
uses those declarations before comparing either values or selected operators.
"""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from .compiled import CompiledModel, Numerics
from .contracts import Interaction, Measure, Prediction, Status


def valid_status(status):
    return (status == Status.OK) | (status == Status.PHYSICAL_ZERO)


def scalar_prediction(value, *, derivative_undefined=False):
    value = jnp.asarray(value)
    status = jnp.where(jnp.isfinite(value),
                       jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK),
                       Status.INVALID_INPUT)
    gradient = jnp.where(valid_status(status) & derivative_undefined,
                         Status.UNDEFINED_DERIVATIVE, status)
    return Prediction(value[None], status[None], gradient[None], jnp.zeros_like(value)[None])


@dataclass(frozen=True)
class PredictionAdapter(CompiledModel):
    requires_checked_composition = True
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    parameter_registry: tuple = ()
    boundary_kernel: object = None
    availability_kernel: object = None

    @property
    def inactive_parameters(self):
        return tuple(name for name, leaf in zip(self.parameter_names, self.parameter_registry) if leaf.activity == 'inactive')

    def _boundaries(self, result, parameters, points):
        if not self.free_parameters:
            return result
        gradient = result.gradient_status
        if self.boundary_kernel is not None:
            boundary = self.boundary_kernel(parameters, points, self.free_parameters)
            gradient = jnp.where(valid_status(gradient) & boundary, Status.UNDEFINED_DERIVATIVE, gradient)
        if self.availability_kernel is not None:
            available = self.availability_kernel(parameters, points, self.free_parameters)
            gradient = jnp.where(valid_status(gradient) & ~jnp.asarray(available, dtype=bool), Status.UNQUALIFIED, gradient)
        return result._replace(gradient_status=gradient)

    def _prediction(self, parameters, points):
        fine = self.prediction_kernel(parameters, points)
        coarse = None if self.coarse_prediction_kernel is None else self.coarse_prediction_kernel(parameters, points)
        return self._qualify_predictions(fine, coarse, parameters, points)

    def _qualify_predictions(self, fine, coarse, parameters, points):
        """Apply the common status, convergence and selected-domain checks."""
        if coarse is None:
            status = _consistent_value_status(fine)
            fine = fine._replace(value_status=status,
                                 gradient_status=jnp.where(valid_status(status), fine.gradient_status, status))
            return self._boundaries(fine, parameters, points)
        fine_status, coarse_status = map(_consistent_value_status, (fine, coarse))
        valid_fine, valid_coarse = map(valid_status, (fine_status, coarse_status))
        error = jnp.where(valid_fine & valid_coarse, jnp.abs(fine.values - coarse.values), jnp.nan)
        tolerance = self.numerics.absolute_tolerance + self.numerics.relative_tolerance * jnp.abs(fine.values)
        converged = jnp.isfinite(error) & (error <= tolerance)
        status = jnp.where(valid_fine, jnp.where(valid_coarse,
                           jnp.where(converged, fine_status, Status.NONCONVERGED),
                           coarse_status), fine_status)
        gradient = jnp.where(valid_status(fine.gradient_status) & ~valid_status(coarse.gradient_status),
                             coarse.gradient_status, fine.gradient_status)
        gradient = jnp.where(valid_status(status), gradient, status)
        return self._boundaries(Prediction(fine.values, status, gradient, error), parameters, points)

    def _selected(self, parameters, points):
        fine, vector, coarse, _ = self._selected_with_prediction(parameters, points)
        return fine, vector, coarse

    def _selected_with_prediction(self, parameters, points):
        p, x = self._validate(parameters, points)
        result = self._prediction(p, x)
        if not bool(jnp.all(jnp.isfinite(result.total))):
            raise ValueError('Derivative unavailable for a required component prediction')
        vector = jnp.asarray([p[name] for name in self.free_parameters], dtype=jnp.float64)
        if not bool(jnp.all(valid_status(result.gradient_status))):
            raise ValueError('Derivative unavailable for a required component prediction')
        if not self.free_parameters:
            return lambda _: result.total, vector, None, result

        def select(kernel):
            def selected(vector):
                local = dict(p)
                local.update(zip(self.free_parameters, vector))
                return kernel(local, x)
            return selected

        coarse = None if self.coarse_kernel is None else select(self.coarse_kernel)
        return select(self.kernel), vector, coarse, result


def _consistent_value_status(prediction):
    valid_value = jnp.isfinite(prediction.values) & (
        (prediction.value_status != Status.PHYSICAL_ZERO) | (prediction.values == 0))
    return jnp.where(valid_status(prediction.value_status) & ~valid_value,
                     Status.INVALID_INPUT, prediction.value_status)


def compile_prediction(spec, *, interaction, observable, coordinates, measure, fine,
                       coarse=None, numerics=None, free_parameters=None, registry=(), boundary=None,
                       available=None, sequential_rows=False, parameter_validator=None):
    """Batch one-component predictions with public value and AD status gates.

    A family compiler validates its source-specific interaction, manifest,
    assets and coordinate semantics before calling this factory. The returned
    adapter assumes a scalar point kernel with one component. An optional
    host parameter validator sees the complete supplied scalar tree, including
    coordinates that do not participate in the selected derivative.
    """
    if not jax.config.x64_enabled:
        raise ValueError('Compiled family profiles require JAX x64')
    if not isinstance(interaction, Interaction) or not isinstance(measure, Measure):
        raise TypeError('Typed Interaction and Measure required')
    if spec.get('schema_version') != 1 or not isinstance(spec.get('reference_profile'), str) or not spec['reference_profile'].strip():
        raise ValueError('Version-1 manifest with explicit reference profile required')
    numerics = Numerics() if numerics is None else numerics
    if not isinstance(numerics, Numerics):
        raise TypeError('Typed Numerics required')
    names = tuple(spec['parameters'])
    if len(registry) != len(names) or len({leaf.identity for leaf in registry}) != len(names):
        raise ValueError('Each parameter needs a distinct resolved consumer identity')
    if not all(type(v) in (float, int) and math.isfinite(v) for v in spec['parameters'].values()):
        raise ValueError('Finite scalar XML defaults required')
    eligible = tuple(name for name, leaf in zip(names, registry)
                     if leaf.kind == 'continuous' and leaf.activity == 'active')
    selected = eligible if free_parameters is None else tuple(free_parameters)
    if len(set(selected)) != len(selected) or not set(selected) <= set(eligible):
        raise ValueError('Select unique active continuous XML coordinates')

    def batch(point):
        def evaluate(parameters, points):
            evaluate_row = lambda row: point(parameters, row)
            prediction = (jax.lax.map(evaluate_row, points) if sequential_rows else
                          jax.vmap(evaluate_row)(points))
            return Prediction(*(jnp.swapaxes(field, 0, 1) for field in prediction))
        return jax.jit(evaluate)

    fine = batch(fine)
    coarse = batch(coarse) if coarse is not None else None
    return PredictionAdapter(spec['algorithm'], spec['configuration'], spec['reference_profile'],
                             interaction, observable, coordinates, measure, names, selected,
                             lambda p, x: fine(p, x).total,
                             None if coarse is None else lambda p, x: coarse(p, x).total,
                             numerics, fine, coarse, tuple(registry), boundary, available,
                             parameter_validator=parameter_validator)
