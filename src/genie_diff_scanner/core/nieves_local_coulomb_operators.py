"""Checked, resumable baseline plus signed Local Coulomb corrections."""
from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import jax.numpy as jnp

from .contracts import Prediction, Status
from .nieves_scaled_operators import ScaledNievesPrediction
from .prediction_adapter import PredictionAdapter, _consistent_value_status, valid_status


class CoulombCorrectionPiece(NamedTuple):
    """One globally normalized radial interval, batched over prediction points.

    ``column`` is the CoulombScale derivative of ``value``. The family compiler
    supplies the exact source-coordinate boundary disposition; this helper
    never suppresses a derivative status. Every field has shape (N,).
    """

    value: object
    column: object
    value_status: object
    gradient_status: object


def _failure(statuses):
    """Preserve required failures; invalid input takes explicit precedence."""
    rows = jnp.stack(statuses)
    return jnp.where(jnp.any(rows == Status.INVALID_INPUT, axis=0),
                     Status.INVALID_INPUT, jnp.max(rows, axis=0))


@dataclass(frozen=True)
class LocalCoulombNievesPrediction(ScaledNievesPrediction):
    coulomb_coordinate: str = ''
    scale_coordinate: str = 'QEL-CC-XSecScale'
    correction_kernel: object = None
    correction_sizes: tuple[int, int] = ()
    correction_piece_size: int = 1
    correction_executor: object = None

    def with_correction_executor(self, executor):
        """Use ``executor(key, evaluate, parameters, points)`` for raw pieces.

        The caller must verify full source, runtime, rule, parameter and point
        identities before replay. Complete coverage, payload consistency,
        statuses, refinement and contractions remain enforced here.
        """
        if not callable(executor):
            raise ValueError('A callable correction executor is required')
        return replace(self, correction_executor=executor)

    def _plan(self, rule):
        size = self.correction_sizes[0 if rule == 'coarse' else 1]
        return tuple((start, min(start+self.correction_piece_size, size))
                     for start in range(0, size, self.correction_piece_size))

    def _correction(self, parameters, points, rule):
        pieces = []
        expected = (points.shape[0],)
        for start, stop in self._plan(rule):
            key = ('correction', rule, start, stop)
            def evaluate():
                return self.correction_kernel(parameters, points, rule, start, stop)
            payload = (evaluate() if self.correction_executor is None else
                       self.correction_executor(key, evaluate, parameters, points))
            if not isinstance(payload, (tuple, list)) or len(payload) != 4:
                raise ValueError('A complete CoulombCorrectionPiece payload is required')
            value, column, status, gradient = map(jnp.asarray, payload)
            if any(row.shape != expected for row in (value, column, status, gradient)):
                raise ValueError('Incomplete batched Coulomb correction piece')
            for row in (status, gradient):
                if (not jnp.issubdtype(row.dtype, jnp.integer) or
                        not bool(jnp.all((row >= Status.OK) & (row <= Status.DIVERGENT)))):
                    raise ValueError('Invalid Coulomb correction status payload')
            consistent = jnp.isfinite(value) & ((status != Status.PHYSICAL_ZERO) | (value == 0))
            status = jnp.where(valid_status(status) & ~consistent, Status.INVALID_INPUT, status)
            gradient = jnp.where(valid_status(gradient) & ~jnp.isfinite(column),
                                 Status.UNQUALIFIED, gradient)
            gradient = jnp.where(valid_status(status), gradient, status)
            pieces.append(CoulombCorrectionPiece(value, column, status, gradient))
        value = jnp.sum(jnp.stack([p.value for p in pieces]), axis=0)
        column = jnp.sum(jnp.stack([p.column for p in pieces]), axis=0)
        status = _failure([p.value_status for p in pieces])
        gradient = _failure([p.gradient_status for p in pieces])
        status = jnp.where(valid_status(status),
                           jnp.where(jnp.isfinite(value),
                               jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK),
                               Status.INVALID_INPUT), status)
        gradient = jnp.where(valid_status(status),
                             jnp.where(valid_status(gradient), status, gradient), status)
        return CoulombCorrectionPiece(value, column, status, gradient)

    def _assemble(self, parameters, points):
        results = {}
        for rule, kernel in (('coarse', self.coarse_prediction_kernel),
                             ('fine', self.prediction_kernel)):
            baseline = kernel(parameters, points)
            if baseline.values.shape != (1, points.shape[0]):
                raise ValueError('A complete one-component Coulomb baseline is required')
            correction = self._correction(parameters, points, rule)
            base_status = _consistent_value_status(baseline)[0]
            status = _failure([base_status, correction.value_status])
            total = baseline.values[0]+correction.value
            good = jnp.isfinite(total) & (total >= 0)
            status = jnp.where(valid_status(status),
                               jnp.where(good, jnp.where(total == 0, Status.PHYSICAL_ZERO, Status.OK),
                                         Status.INVALID_INPUT), status)
            gradient = _failure([baseline.gradient_status[0], correction.gradient_status])
            gradient = jnp.where(valid_status(status),
                                 jnp.where(valid_status(gradient), status, gradient), status)
            results[rule] = (baseline.values[0], correction,
                Prediction(total[None, :], status[None, :], gradient[None, :],
                           jnp.zeros_like(total)[None, :]))
        coarse, fine = results['coarse'], results['fine']
        a, b = fine[2], coarse[2]
        good = valid_status(a.value_status) & valid_status(b.value_status)
        total_error = jnp.abs(a.values-b.values)
        term_error = jnp.maximum(jnp.abs(fine[0]-coarse[0]),
                                 jnp.abs(fine[1].value-coarse[1].value))[None, :]
        tolerance = (self.numerics.absolute_tolerance +
                     min(self.numerics.relative_tolerance, 3e-6)*jnp.abs(a.values))
        # Opposing baseline/correction errors cannot hide failed quadrature.
        error = jnp.where(good, jnp.maximum(total_error, term_error), jnp.nan)
        converged = jnp.isfinite(error) & (error <= tolerance)
        status = jnp.where(valid_status(a.value_status),
                           jnp.where(valid_status(b.value_status),
                                     jnp.where(converged, a.value_status, Status.NONCONVERGED),
                                     b.value_status), a.value_status)
        gradient = _failure([a.gradient_status[0], b.gradient_status[0]])[None, :]
        gradient = jnp.where(valid_status(status),
                             jnp.where(valid_status(gradient), status, gradient), status)
        result = self._boundaries(Prediction(a.values, status, gradient, error), parameters, points)
        return result, fine[1].column, coarse[1].column

    def _prediction(self, parameters, points):
        return self._assemble(parameters, points)[0]

    def _checked_columns(self, parameters, points):
        p, x = self._validate(parameters, points)
        result, fine, coarse = self._assemble(p, x)
        if not bool(jnp.all(valid_status(result.value_status) & valid_status(result.gradient_status))):
            raise ValueError('Derivative unavailable for a required Coulomb baseline or correction')
        supported = {self.coulomb_coordinate, self.scale_coordinate}
        if not set(self.free_parameters) <= supported:
            raise ValueError('Unqualified Local Coulomb response coordinate')
        columns = {}
        if self.coulomb_coordinate in self.free_parameters:
            key = self.coulomb_coordinate
            columns[key] = self._paired(fine, coarse, jnp.maximum(jnp.abs(p[key]), .01),
                                        jnp.abs(result.total))
        if self.scale_coordinate in self.free_parameters:
            key = self.scale_coordinate
            if not bool(p[key] > 0):
                raise ValueError('The exact total-scale column requires a positive scale')
            columns[key] = result.total/p[key]
        matrix = (jnp.stack([columns[k] for k in self.free_parameters], axis=1)
                  if self.free_parameters else jnp.zeros((x.shape[0], 0)))
        return result.total, matrix

    def jacobian(self, parameters, points):
        return self._checked_columns(parameters, points)[1]

    def jvp(self, parameters, points, direction):
        direction = jnp.asarray(direction, dtype=jnp.float64)
        if direction.shape != (len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        rate, columns = self._checked_columns(parameters, points)
        return rate, columns @ direction

    def vjp(self, parameters, points, cotangent):
        rate, columns = self._checked_columns(parameters, points)
        cotangent = jnp.asarray(cotangent, dtype=jnp.float64)
        if cotangent.shape != rate.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return rate, cotangent @ columns


def with_local_coulomb_correction(adapter, *, coulomb_coordinate, correction_kernel,
                                 correction_sizes, piece_size,
                                 scale_coordinate='QEL-CC-XSecScale'):
    """Attach a source-qualified signed correction to a no-Coulomb adapter.

    The family compiler owns physical-domain qualification, exact scalar role
    mapping and any coordinate-specific boundary proof. A correction kernel
    consumes ``(parameters, points, rule_name, start, stop)`` and must retain
    normalization from the complete rule when returning a partial interval.
    """
    if not isinstance(adapter, PredictionAdapter) or adapter.coarse_prediction_kernel is None:
        raise ValueError('Paired no-Coulomb prediction kernels are required')
    if (not callable(correction_kernel) or len(correction_sizes) != 2 or
            any(type(size) is not int or size < 1 for size in correction_sizes) or
            type(piece_size) is not int or piece_size < 1):
        raise ValueError('Complete positive static correction sizes and piece size required')
    if (coulomb_coordinate == scale_coordinate or
            not {coulomb_coordinate, scale_coordinate} <= set(adapter.parameter_names)):
        raise ValueError('Distinct Coulomb and total-scale coordinates are required')
    if not set(adapter.free_parameters) <= {coulomb_coordinate, scale_coordinate}:
        raise ValueError('Only qualified Coulomb and total-scale columns may be selected')
    def raw(rule, kernel, size):
        def value(parameters, points):
            total = kernel(parameters, points).values[0]
            for start in range(0, size, piece_size):
                total = total + correction_kernel(parameters, points, rule, start,
                                                  min(start+piece_size, size)).value
            return total
        return value
    values = {field.name:getattr(adapter, field.name) for field in fields(PredictionAdapter)}
    values.update(kernel=raw('fine', adapter.prediction_kernel, correction_sizes[1]),
                  coarse_kernel=raw('coarse', adapter.coarse_prediction_kernel, correction_sizes[0]))
    return LocalCoulombNievesPrediction(**values, coulomb_coordinate=coulomb_coordinate,
        scale_coordinate=scale_coordinate, correction_kernel=correction_kernel,
        correction_sizes=tuple(correction_sizes), correction_piece_size=piece_size,
        transpose_from_jacobian=True)
