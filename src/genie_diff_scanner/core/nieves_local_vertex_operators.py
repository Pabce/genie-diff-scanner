"""Exact checked columns for the stock Nieves vertex-only response."""
from dataclasses import dataclass, fields, replace

import jax.numpy as jnp

from .prediction_adapter import valid_status
from .nieves_scaled_operators import ScaledNievesPrediction


@dataclass(frozen=True)
class LocalVertexNievesPrediction(ScaledNievesPrediction):
    """Combine exact vertex/scale columns with bounded full-law amplitude AD."""
    vertex_coordinate: str = ''
    endpoint_kernel: object = None
    amplitude_coordinates: tuple = ()
    inactive_branch_coordinates: tuple = ()
    shape_coordinate: str = ''
    shape_kernel: object = None
    shape_executor: object = None

    def with_shape_executor(self, executor):
        """Supply an executor for complete normalized momentum-shape pieces."""
        if self.shape_kernel is None or not callable(executor):
            raise ValueError('Expected a callable executor for the configured Local shape column')
        return replace(self, shape_executor=executor)

    def _local_columns(self, parameters, points):
        p,x = self._validate(parameters,points)
        checked = self._prediction(p,x)
        if not bool(jnp.all(valid_status(checked.gradient_status)&valid_status(checked.value_status))):
            raise ValueError('Derivative unavailable for the selected stock Local vertex response')
        fine = checked.total
        all_columns = {}
        if self.vertex_coordinate in self.free_parameters:
            coarse = self.coarse_prediction_kernel(p,x).total
            endpoint_fine, endpoint_coarse, factor, good = self.endpoint_kernel(p,x)
            a,b = factor*(endpoint_fine-fine),factor*(endpoint_coarse-coarse)
            tolerance = min(self.numerics.relative_tolerance,3e-7)
            if not bool(jnp.all(good & jnp.isfinite(a) & jnp.isfinite(b)
                               & (jnp.abs(a-b)<=tolerance*jnp.abs(a)))):
                raise ValueError('Nieves vertex derivative did not converge under the paired relative rules')
            all_columns[self.vertex_coordinate] = a
        key = 'QEL-CC-XSecScale'
        if key in self.free_parameters:
            all_columns[key] = fine/p[key]
        for key in self.inactive_branch_coordinates:
            if key in self.free_parameters:
                all_columns[key] = jnp.zeros_like(fine)
        if self.shape_coordinate in self.free_parameters:
            coarse, shape, good = self.shape_kernel(p, x, self.shape_executor)
            tolerance = min(self.numerics.relative_tolerance, 3e-6)
            width = abs(p[self.shape_coordinate])
            bound = tolerance*jnp.abs(fine) + self.numerics.absolute_tolerance
            if not bool(jnp.all(good & jnp.isfinite(coarse) & jnp.isfinite(shape)
                                & (jnp.abs(shape-coarse)*width<=bound))):
                raise ValueError('Nieves Local momentum-shape derivative did not converge')
            all_columns[self.shape_coordinate] = shape
        amplitude = tuple(k for k in self.free_parameters if k not in all_columns)
        if not set(amplitude) <= set(self.amplitude_coordinates):
            raise ValueError('Unqualified stock Local response coordinate')
        if amplitude:
            vector = jnp.asarray([p[key] for key in amplitude],dtype=jnp.float64)
            def select(kernel):
                def evaluate(values):
                    updated = dict(p)
                    updated.update(zip(amplitude,values))
                    return kernel(updated,x)
                return evaluate
            # Reuse the already checked rate. Re-evaluating a selected-vector
            # nominal retraces the complete transfer law with strong scalar
            # types before computing any column, without adding a new gate.
            coarse = None if self.coarse_kernel is None else select(self.coarse_kernel)
            derivatives = ScaledNievesPrediction._columns(
                self,select(self.kernel),vector,coarse,rate=fine,parameters=p,points=x)
            all_columns.update((key,derivatives[:,i]) for i,key in enumerate(amplitude))
        columns = (jnp.stack([all_columns[k] for k in self.free_parameters],axis=1)
                   if self.free_parameters else jnp.zeros((fine.size,0)))
        return fine, columns

    def jacobian(self, parameters, points):
        return self._local_columns(parameters,points)[1]

    def jvp(self, parameters, points, direction):
        direction = jnp.asarray(direction,dtype=jnp.float64)
        if direction.shape!=(len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        rate,columns = self._local_columns(parameters,points)
        return rate,columns @ direction

    def vjp(self, parameters, points, cotangent):
        rate,columns = self._local_columns(parameters,points)
        cotangent = jnp.asarray(cotangent,dtype=jnp.float64)
        if cotangent.shape!=rate.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return rate,cotangent @ columns


def with_local_vertex_columns(adapter, *, vertex_coordinate, endpoint_kernel,
                              amplitude_coordinates=(), inactive_branch_coordinates=(),
                              shape_coordinate='', shape_kernel=None):
    return LocalVertexNievesPrediction(**{field.name:getattr(adapter,field.name)
                                         for field in fields(adapter)},
                                      vertex_coordinate=vertex_coordinate,endpoint_kernel=endpoint_kernel,
                                      amplitude_coordinates=tuple(amplitude_coordinates),
                                      inactive_branch_coordinates=tuple(inactive_branch_coordinates),
                                      shape_coordinate=shape_coordinate,shape_kernel=shape_kernel,
                                      transpose_from_jacobian=True,forward_column_batch_size=4)
