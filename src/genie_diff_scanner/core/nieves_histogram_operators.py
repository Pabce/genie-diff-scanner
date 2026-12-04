"""Checked shape derivatives on fixed native histogram bins."""
from dataclasses import dataclass, fields

import jax.numpy as jnp

from .nieves_scaled_operators import ScaledNievesPrediction


@dataclass(frozen=True)
class FixedBinNievesPrediction(ScaledNievesPrediction):
    shape_coordinates: tuple[str,...] = ()
    shape_kernel: object = None
    amplitude_coordinates: tuple[str,...] = ()
    inactive_branch_coordinates: tuple[str,...] = ()

    def _columns(self, fine, selected, coarse, rate=None, *, parameters=None, points=None):
        if rate is None:
            rate=fine(selected)
        if not self.free_parameters:
            return jnp.zeros((rate.size,0),dtype=rate.dtype)
        p,x=self._validate(parameters,points)
        columns={}
        shapes=tuple(k for k in self.free_parameters if k in self.shape_coordinates)
        if shapes:
            indices=jnp.asarray(tuple(self.shape_coordinates.index(k) for k in shapes))
            low,high,valid=self.shape_kernel(p,x)
            expected=(rate.size,len(self.shape_coordinates))
            if low.shape!=expected or high.shape!=expected or valid.shape!=rate.shape:
                raise ValueError('Incomplete fixed-bin Nieves conditional response')
            if not bool(jnp.all(valid)):
                raise ValueError('Required fixed-bin Nieves conditional response is unavailable')
            scale=jnp.maximum(jnp.abs(jnp.asarray([p[k] for k in shapes])),.01)
            checked=self._paired(high[:,indices],low[:,indices],scale,jnp.abs(rate)[:,None])
            columns.update((k,checked[:,i]) for i,k in enumerate(shapes))
        key='QEL-CC-XSecScale'
        if key in self.free_parameters and key in self.amplitude_coordinates:
            columns[key]=rate/p[key]
        for key in self.inactive_branch_coordinates:
            if key in self.free_parameters:columns[key]=jnp.zeros_like(rate)
        amplitude=tuple(k for k in self.free_parameters if k not in columns)
        if not set(amplitude)<=set(self.amplitude_coordinates):
            raise ValueError('Unqualified fixed-bin Nieves response coordinate')
        if amplitude:
            vector=jnp.asarray([p[k] for k in amplitude],dtype=jnp.float64)
            def select(kernel):
                def evaluate(values):
                    updated=dict(p);updated.update(zip(amplitude,values,strict=True))
                    return kernel(updated,x)
                return evaluate
            lower=None if self.coarse_kernel is None else select(self.coarse_kernel)
            checked=ScaledNievesPrediction._columns(self,select(self.kernel),vector,lower,
                rate=rate,parameters=p,points=x)
            columns.update((k,checked[:,i]) for i,k in enumerate(amplitude))
        return jnp.stack([columns[k] for k in self.free_parameters],axis=1)

    def jvp(self, parameters, points, direction):
        fine,selected,coarse=self._selected(parameters,points)
        direction=jnp.asarray(direction,dtype=jnp.float64)
        if direction.shape!=selected.shape or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        rate=fine(selected)
        jacobian=self._columns(fine,selected,coarse,rate,parameters=parameters,points=points)
        return rate,jacobian @ direction


def with_fixed_bin_columns(adapter, *, coordinates, kernel, amplitude_coordinates=(),
                           inactive_branch_coordinates=()):
    return FixedBinNievesPrediction(**{field.name:getattr(adapter,field.name)
                                       for field in fields(adapter)},
        transpose_from_jacobian=True,forward_column_batch_size=4,
        shape_coordinates=tuple(coordinates),shape_kernel=kernel,
        amplitude_coordinates=tuple(amplitude_coordinates),
        inactive_branch_coordinates=tuple(inactive_branch_coordinates))
