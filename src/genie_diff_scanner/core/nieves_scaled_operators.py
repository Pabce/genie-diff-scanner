"""Yield-scaled paired derivative checks for qualified Nieves compositions."""
from dataclasses import dataclass, fields, replace

import jax
import jax.numpy as jnp

from .prediction_adapter import PredictionAdapter


@dataclass(frozen=True)
class ScaledNievesPrediction(PredictionAdapter):
    """Compare direct AD operators in the same norm used by native stencils.

    The paired column bound is |dJ_i| * s_i <= tol * |rate|, with s_i the
    selected XML scale and a separate absolute yield floor. The JVP and VJP
    bounds follow from the triangle inequality in that column norm. A small
    derivative or cancellation does not divide by the nearly zero operator.
    """

    transpose_from_jacobian: bool = False
    forward_column_batch_size: int = 0
    column_executor: object = None

    def with_column_executor(self, executor):
        """Bind a resumable executor for complete forward-column batches.

        ``executor(key, evaluate, parameters, points)`` returns one batch.
        Reuse must match the full parameters, points, source, rules and runtime;
        the public paired convergence and contraction gates still run here.
        """
        if not callable(executor) or not self.forward_column_batch_size:
            raise ValueError('A bounded forward-column adapter and callable executor are required')
        return replace(self, column_executor=executor)

    def _column_convergence(self, fine, coarse, error_scale, yield_scale, absolute_scale=1.):
        tolerance = min(self.numerics.relative_tolerance, 3e-6)
        bound = self.numerics.absolute_tolerance*absolute_scale + tolerance*yield_scale
        return (jnp.isfinite(fine) & jnp.isfinite(coarse) & jnp.isfinite(bound)
                     & (jnp.abs(fine-coarse)*error_scale <= bound))

    def _paired(self, fine, coarse, error_scale, yield_scale, absolute_scale=1.):
        converged = self._column_convergence(fine, coarse, error_scale, yield_scale, absolute_scale)
        if not bool(jnp.all(converged)):
            raise ValueError('Nieves derivative did not converge under the paired yield-scaled rules')
        return fine

    def _columns(self, fine, selected, coarse, rate=None, *, parameters=None, points=None):
        if rate is None:
            rate = fine(selected)
        def columns(kernel, rule):
            width = self.forward_column_batch_size
            if not width or (selected.size <= width and self.column_executor is None):
                return jax.jacfwd(kernel)(selected)
            # Independent forward directions retain the complete parameter
            # tree and moving support. Bound the simultaneous tangent width,
            # without retaining a whole transfer trajectory for reverse AD.
            blocks = []
            for start in range(0, selected.size, width):
                end = min(start+width, selected.size)
                def evaluate():
                    def partial(values):
                        return kernel(selected.at[start:end].set(values))
                    return jax.jit(jax.jacfwd(partial))(selected[start:end])
                block = (evaluate() if self.column_executor is None else
                         self.column_executor((rule,start,end),evaluate,parameters,points))
                block = jnp.asarray(block)
                if block.shape != (rate.size,end-start):
                    raise ValueError('Forward-column executor returned an incomplete batch')
                block.block_until_ready()
                blocks.append(block)
            return jnp.concatenate(blocks, axis=1)

        derivative = columns(fine,'fine')
        if coarse is None:
            return self._checked_derivative(derivative,None)
        scale = jnp.maximum(jnp.abs(selected), .01)
        return self._paired(derivative,columns(coarse,'coarse'),scale,jnp.abs(rate)[:,None])

    def jacobian(self, parameters, points):
        fine, selected, coarse, prediction = self._selected_with_prediction(parameters, points)
        return self._columns(fine, selected, coarse, prediction.total,
                             parameters=parameters, points=points)

    def jvp(self, parameters, points, direction):
        fine, selected, coarse, prediction = self._selected_with_prediction(parameters, points)
        direction = jnp.asarray(direction,dtype=jnp.float64)
        if direction.shape!=selected.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        if self.column_executor is not None and selected.size:
            # Paired per-column convergence also bounds the contraction
            # by the direction norm used by the direct product below.
            rate = prediction.total
            columns = self._columns(fine, selected, coarse, rate,
                                    parameters=parameters, points=points)
            return rate, self._checked_derivative(columns @ direction, None)
        rate, derivative = jax.jvp(fine,(selected,),(direction,))
        if coarse is None:
            return rate,self._checked_derivative(derivative,None)
        other = jax.jvp(coarse,(selected,),(direction,))[1]
        scale = jnp.maximum(jnp.abs(selected),.01)
        norm = jnp.sum(jnp.abs(direction)/scale)
        return rate,self._paired(derivative,other,1.,jnp.abs(rate)*norm,norm)

    def vjp(self, parameters, points, cotangent):
        fine, selected, coarse, prediction = self._selected_with_prediction(parameters, points)
        if self.transpose_from_jacobian:
            rate = prediction.total
        else:
            rate, pullback = jax.vjp(fine,selected)
        cotangent = jnp.asarray(cotangent,dtype=jnp.float64)
        if cotangent.shape!=rate.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        if self.transpose_from_jacobian:
            # The column gate implies the corresponding cotangent bound by
            # the triangle inequality. Reusing forward AD avoids retaining
            # an entire nested transfer/medium trajectory in reverse mode.
            return rate,cotangent @ self._columns(fine,selected,coarse,rate,
                                                parameters=parameters,points=points)
        derivative = pullback(cotangent)[0]
        if coarse is None:
            return rate,self._checked_derivative(derivative,None)
        other = jax.vjp(coarse,selected)[1](cotangent)[0]
        scale = jnp.maximum(jnp.abs(selected),.01)
        norm = jnp.sum(jnp.abs(cotangent)*jnp.abs(rate))
        return rate,self._paired(derivative,other,scale,norm,jnp.sum(jnp.abs(cotangent)))


def with_yield_scaled_derivatives(adapter, *, transpose_from_jacobian=False,
                                  forward_column_batch_size=0):
    return ScaledNievesPrediction(**{field.name:getattr(adapter,field.name)
                                     for field in fields(adapter)},
                                  transpose_from_jacobian=transpose_from_jacobian,
                                  forward_column_batch_size=forward_column_batch_size)
