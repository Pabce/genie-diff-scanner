"""Staged checked composition of the no-RPA owner and a distinct RPA correction."""
from dataclasses import dataclass, fields, replace

import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Prediction, Status
from genie_diff_scanner.core.nieves_local_coulomb_operators import CoulombCorrectionPiece, _failure
from genie_diff_scanner.core.nieves_coulomb_matrix import CoulombMatrixPrediction
from genie_diff_scanner.core.prediction_adapter import valid_status


@dataclass(frozen=True)
class GeneratedRPAMatrix(CoulombMatrixPrediction):
    rpa_kernel: object = None
    rpa_chunks: tuple = ()

    def _validate(self, parameters, points):
        parameters, points = super()._validate(parameters, points)
        if np.asarray(points).shape != (1, 1) or float(points[0, 0]) != 1.:
            raise ValueError('Expected the qualified 1 GeV generated RPA point')
        return parameters, points

    def _rpa(self, parameters, points, rule):
        count = self.rpa_chunks[rule=='fine']
        pieces=[]
        for index in range(count):
            key=('generated_rpa',rule,index,self.response_coordinates)
            payload=self._execute(parameters,points,rule,key,
                lambda: self.rpa_kernel(parameters,points,rule,index))
            pieces.append(self._payload(payload,points))
        value=jnp.sum(jnp.stack([part[0] for part in pieces]),axis=0)
        columns=jnp.sum(jnp.stack([part[1] for part in pieces]),axis=0)
        status=_failure([part[2] for part in pieces])
        column_status=_failure([part[3] for part in pieces])
        gradient=_failure(list(column_status.T)) if self.response_coordinates else status
        return CoulombCorrectionPiece(value,columns,status,gradient)

    def _inputs(self, parameters, points):
        original=super()._inputs(parameters,points)
        additional = {rule: self._rpa(parameters,points,rule) for rule in ('coarse','fine')}
        completed={}
        for rule, incoming in original.items():
            baseline,coulomb,without,columns=incoming
            delta=additional[rule]
            status=_failure([without.value_status[0],delta.value_status])
            gradient=_failure([without.gradient_status[0],delta.gradient_status])
            value=without.values[0]+delta.value
            status=jnp.where(valid_status(status),jnp.where(jnp.isfinite(value)&(value>=0.),
                jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK), Status.INVALID_INPUT),status)
            gradient=jnp.where(valid_status(status),jnp.where(valid_status(gradient),status,gradient),status)
            composed=Prediction(value[None,:],status[None,:],gradient[None,:],jnp.zeros_like(value)[None,:])
            correction=CoulombCorrectionPiece(coulomb.value+delta.value,coulomb.column+delta.column,
                _failure([coulomb.value_status,delta.value_status]),_failure([coulomb.gradient_status,delta.gradient_status]))
            completed[rule]=(baseline,correction,composed,columns)
        completed['no_rpa']=original
        completed['rpa']=additional
        return completed

    def _refine(self, inputs, parameters, points):
        prediction=super()._refine(inputs,parameters,points)
        original=inputs['no_rpa']
        fine,coarse=original['fine'],original['coarse']
        delta=inputs['rpa']
        values=(jnp.abs(fine[0].values-coarse[0].values),jnp.abs(fine[1].value-coarse[1].value),
                jnp.abs(delta['fine'].value-delta['coarse'].value))
        error=jnp.maximum(prediction.errors,sum(values))
        tolerance=self.numerics.absolute_tolerance+min(self.numerics.relative_tolerance,3e-6)*jnp.abs(prediction.values)
        status=jnp.where(valid_status(prediction.value_status)&(error>tolerance),Status.NONCONVERGED,prediction.value_status)
        pieces=(jnp.abs(fine[3]-coarse[3]),jnp.abs(fine[1].column-coarse[1].column),
                jnp.abs(delta['fine'].column-delta['coarse'].column))
        scales=jnp.asarray([jnp.maximum(jnp.abs(parameters[k]),floor)
                            for k,floor in zip(self.response_coordinates,self.column_floors,strict=True)])
        bad=jnp.any(sum(pieces)*scales>tolerance.T,axis=1)[None,:]
        gradient=jnp.where(valid_status(status),jnp.where(bad,Status.NONCONVERGED,prediction.gradient_status),status)
        return prediction._replace(value_status=status,gradient_status=gradient,errors=error)



def _raw_requires_checked_composition(*_args, **_kwargs):
    raise NotImplementedError('Generated RPA owning totals require the checked value and response API')

def attach_generated_rpa(model, *, correction, chunks, measure_sha256):
    """The stage accepts only a complete normalized measure from the compiler."""
    if (not isinstance(model,CoulombMatrixPrediction) or not callable(correction)
            or len(chunks)!=2 or any(type(n) is not int or n<1 for n in chunks)
            or len(measure_sha256)!=64):
        raise ValueError('Both complete normalized generated RPA plans are required')
    expected={'CoulombScale','QvalueShiftDefault'}
    if set(model.response_coordinates)!=expected:
        raise ValueError('The staged generated RPA owner requires both physical response directions')
    values={field.name:getattr(model,field.name) for field in fields(CoulombMatrixPrediction)}
    values.update(kernel=_raw_requires_checked_composition,coarse_kernel=_raw_requires_checked_composition)
    values['replay_provenance']=tuple(sorted(dict(model.replay_provenance,
                                                 generated_rpa_measure=measure_sha256).items()))
    return GeneratedRPAMatrix(**values,rpa_kernel=correction,rpa_chunks=tuple(chunks))
