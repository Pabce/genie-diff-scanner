"""Paired baseline and signed Coulomb response matrices with checked products."""
from dataclasses import dataclass, fields, replace
import hashlib
import json
import math

import jax.numpy as jnp
import numpy as np

from genie_diff_scanner.core.contracts import Prediction, Status
from genie_diff_scanner.core.nieves_local_coulomb_operators import CoulombCorrectionPiece, _failure
from genie_diff_scanner.core.nieves_scaled_operators import ScaledNievesPrediction
from genie_diff_scanner.core.prediction_adapter import PredictionAdapter, _consistent_value_status, valid_status


@dataclass(frozen=True)
class CoulombMatrixPrediction(ScaledNievesPrediction):
    response_coordinates: tuple = ()
    column_floors: tuple = ()
    scale_coordinate: str = 'QEL-CC-XSecScale'
    cabibbo_coordinate: str | None = None
    inactive_coordinates: tuple = ()
    correction_kernel: object = None
    baseline_column_kernel: object = None
    correction_sizes: tuple = ()
    piece_size: int = 1
    replay_provenance: tuple = ()
    piece_executor: object = None
    prepare_kernel: object = None

    def with_piece_executor(self, executor, *, source_sha256, runtime_sha256):
        if not callable(executor):
            raise ValueError('A callable complete-payload executor is required')
        if not all(isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in (source_sha256,runtime_sha256)):
            raise ValueError('A verified source and runtime identity are required for persisted replay')
        pins = dict(self.replay_provenance, source=source_sha256, runtime=runtime_sha256)
        return replace(self, piece_executor=executor, replay_provenance=tuple(sorted(pins.items())))

    def _identity(self, parameters, points, rule, key):
        """Bind replays to declared sealed provenance and exact scalar inputs.

        Source/runtime/rule digests must be independently verified by the
        qualification caller. This token checks replay consistency with those
        declarations and cannot establish their external truth.
        """
        digest=hashlib.sha256()
        digest.update(json.dumps((self.replay_provenance,rule,key,self.response_coordinates),
                                 separators=(',',':')).encode())
        for name in sorted(parameters):
            array=np.ascontiguousarray(np.asarray(parameters[name]))
            digest.update(name.encode())
            digest.update(str((array.dtype.str,array.shape)).encode())
            digest.update(array.tobytes())
        array=np.ascontiguousarray(np.asarray(points))
        digest.update(str((array.dtype.str,array.shape)).encode())
        digest.update(array.tobytes())
        return digest.hexdigest()

    def _execute(self, parameters, points, rule, key, evaluate):
        if self.piece_executor is None:
            return evaluate()
        identity=self._identity(parameters,points,rule,key)
        def payload_digest(payload):
            if not isinstance(payload,(tuple,list)) or len(payload)!=4:
                raise ValueError('A complete payload is required for the replay digest')
            digest=hashlib.sha256()
            for field in payload:
                array=np.ascontiguousarray(np.asarray(field))
                digest.update(str((array.dtype.str,array.shape)).encode())
                digest.update(array.tobytes())
            return digest.hexdigest()
        def sealed():
            payload=evaluate()
            return dict(identity=identity,payload=payload,payload_sha256=payload_digest(payload))
        packet=self.piece_executor(key,sealed,parameters,points)
        if not isinstance(packet,dict) or set(packet)!={'identity','payload','payload_sha256'} or packet['identity']!=identity:
            raise ValueError('Stale or incomplete source/runtime/input replay identity')
        if packet['payload_sha256']!=payload_digest(packet['payload']):
            raise ValueError('Corrupted replay payload digest')
        return packet['payload']

    def _payload(self, payload, points):
        if not isinstance(payload,(tuple,list)) or len(payload)!=4:
            raise ValueError('A complete value, matrix and two-status payload is required')
        value,columns,status,gradient=map(jnp.asarray,payload)
        row_shape=(points.shape[0],)
        matrix_shape=(*row_shape,len(self.response_coordinates))
        if value.shape!=row_shape or status.shape!=row_shape or columns.shape!=matrix_shape or gradient.shape!=matrix_shape:
            raise ValueError('Incomplete ordered response-column payload')
        for flags in (status,gradient):
            if (not jnp.issubdtype(flags.dtype,jnp.integer) or
                    not bool(jnp.all((flags>=Status.OK)&(flags<=Status.DIVERGENT)))):
                raise ValueError('Invalid response status payload')
        consistent=jnp.isfinite(value)&((status!=Status.PHYSICAL_ZERO)|(value==0.))
        status=jnp.where(valid_status(status)&~consistent,Status.INVALID_INPUT,status)
        gradient=jnp.where(valid_status(gradient)&~jnp.isfinite(columns),Status.UNQUALIFIED,gradient)
        gradient=jnp.where(valid_status(status)[:,None],gradient,status[:,None])
        return value,columns,status,gradient

    def _correction(self, parameters, points, rule):
        size=self.correction_sizes[0 if rule=='coarse' else 1]
        prepared=None if self.prepare_kernel is None else self.prepare_kernel(parameters,points,rule)
        rows=[]
        for start in range(0,size,self.piece_size):
            stop=min(start+self.piece_size,size)
            key=('correction',rule,start,stop,self.response_coordinates)
            payload=self._execute(parameters,points,rule,key,
                lambda:(self.correction_kernel(parameters,points,rule,start,stop) if self.prepare_kernel is None else
                        self.correction_kernel(parameters,points,rule,start,stop,prepared)))
            rows.append(self._payload(payload,points))
        value=jnp.sum(jnp.stack([r[0] for r in rows]),axis=0)
        columns=jnp.sum(jnp.stack([r[1] for r in rows]),axis=0)
        status=_failure([r[2] for r in rows])
        flags=_failure([r[3] for r in rows])
        status=jnp.where(valid_status(status),jnp.where(jnp.isfinite(value),
            jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK),Status.INVALID_INPUT),status)
        gradient=(_failure([flags[:,i] for i in range(flags.shape[1])])
                  if flags.shape[1] else status)
        gradient=jnp.where(valid_status(status),jnp.where(valid_status(gradient),status,gradient),status)
        return CoulombCorrectionPiece(value,columns,status,gradient)

    def _inputs(self, parameters, points):
        result={}
        for rule in ('coarse','fine'):
            key=('baseline_columns',rule,self.response_coordinates)
            payload=self._execute(parameters,points,rule,key,
                lambda:self.baseline_column_kernel(parameters,points,rule,self.response_coordinates))
            value,columns,flags,gradients=self._payload(payload,points)
            flags=jnp.where(valid_status(flags) & (value < 0.), Status.INVALID_INPUT, flags)
            grad=_failure(list(gradients.T)) if self.response_coordinates else flags
            baseline=Prediction(value[None,:],flags[None,:],grad[None,:],jnp.zeros_like(value)[None,:])
            correction=self._correction(parameters,points,rule)
            status=_failure([_consistent_value_status(baseline)[0],correction.value_status])
            total=baseline.values[0]+correction.value
            status=jnp.where(valid_status(status),jnp.where(jnp.isfinite(total)&(total>=0.),
                jnp.where(total==0.,Status.PHYSICAL_ZERO,Status.OK),Status.INVALID_INPUT),status)
            gradient=_failure([baseline.gradient_status[0],correction.gradient_status])
            gradient=jnp.where(valid_status(status),jnp.where(valid_status(gradient),status,gradient),status)
            result[rule]=(baseline,correction,Prediction(total[None,:],status[None,:],
                gradient[None,:],jnp.zeros_like(total)[None,:]),columns)
        return result

    def _refine(self, inputs, parameters, points):
        coarse,fine=inputs['coarse'],inputs['fine']
        a,b=fine[2],coarse[2]
        good=valid_status(a.value_status)&valid_status(b.value_status)
        error=jnp.maximum(jnp.abs(a.values-b.values),jnp.maximum(
            jnp.abs(fine[0].values-coarse[0].values),
            jnp.abs(fine[1].value-coarse[1].value)[None,:]))
        tolerance=self.numerics.absolute_tolerance+min(self.numerics.relative_tolerance,3e-6)*jnp.abs(a.values)
        error=jnp.where(good,error,jnp.nan)
        status=jnp.where(valid_status(a.value_status),jnp.where(valid_status(b.value_status),
            jnp.where(jnp.isfinite(error)&(error<=tolerance),a.value_status,Status.NONCONVERGED),b.value_status),a.value_status)
        gradient=_failure([a.gradient_status[0],b.gradient_status[0]])[None,:]
        gradient=jnp.where(valid_status(status),jnp.where(valid_status(gradient),status,gradient),status)
        return self._boundaries(Prediction(a.values,status,gradient,error),parameters,points)

    def _prediction(self, parameters, points):
        return self._refine(self._inputs(parameters,points),parameters,points)

    def _checked_columns(self, parameters, points):
        p,x=self._validate(parameters,points)
        inputs=self._inputs(p,x)
        prediction=self._refine(inputs,p,x)
        if not bool(jnp.all(valid_status(prediction.value_status)&valid_status(prediction.gradient_status))):
            raise ValueError('Required baseline or correction unavailable')
        baseline={rule:inputs[rule][3] for rule in ('coarse','fine')}
        selected={}
        for index,(name,floor) in enumerate(zip(self.response_coordinates,self.column_floors,strict=True)):
            scale=jnp.maximum(jnp.abs(p[name]),floor)
            base=self._paired(baseline['fine'][:,index],baseline['coarse'][:,index],scale,jnp.abs(prediction.total))
            correction=self._paired(inputs['fine'][1].column[:,index],inputs['coarse'][1].column[:,index],scale,jnp.abs(prediction.total))
            selected[name]=self._paired(base+correction,
                baseline['coarse'][:,index]+inputs['coarse'][1].column[:,index],scale,jnp.abs(prediction.total))
        if self.scale_coordinate in self.free_parameters:
            if not bool(p[self.scale_coordinate]>0.):
                raise ValueError('Exact total scale requires a positive coordinate')
            selected[self.scale_coordinate]=prediction.total/p[self.scale_coordinate]
        if self.cabibbo_coordinate in self.free_parameters:
            angle = p[self.cabibbo_coordinate]
            cosine = jnp.cos(angle)
            selected[self.cabibbo_coordinate] = jnp.where(cosine == 0., 0.,
                -2. * jnp.sin(angle) * prediction.total / jnp.where(cosine == 0., 1., cosine))
        selected.update({name: jnp.zeros_like(prediction.total) for name in self.inactive_coordinates})
        matrix=(jnp.stack([selected[k] for k in self.free_parameters],axis=1)
                if self.free_parameters else jnp.zeros((x.shape[0],0)))
        return prediction.total,matrix

    def jacobian(self, parameters, points):
        return self._checked_columns(parameters,points)[1]

    def jvp(self, parameters, points, direction):
        direction=jnp.asarray(direction,dtype=jnp.float64)
        if direction.shape!=(len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value,matrix=self._checked_columns(parameters,points)
        return value,matrix@direction

    def vjp(self, parameters, points, cotangent):
        value,matrix=self._checked_columns(parameters,points)
        cotangent=jnp.asarray(cotangent,dtype=jnp.float64)
        if cotangent.shape!=value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        return value,cotangent@matrix


def with_coulomb_response_columns(adapter, *, response_coordinates, column_floors,
        correction_kernel, baseline_column_kernel, correction_sizes, piece_size,
        provenance, scale_coordinate='QEL-CC-XSecScale', prepare_kernel=None,
        cabibbo_coordinate=None, inactive_coordinates=()):
    """Attach an explicitly ordered, externally qualified response matrix.

    Every raw payload is (value[N], columns[N,K], value_status[N],
    gradient_status[N,K]). The baseline callback receives the exact ordered
    coordinate tuple. Both terms and their sum pass full-column gates before
    any product. Executors receive an identity-bearing complete packet.
    A replay executor supplies its verified source and runtime identities.
    """
    coordinates=tuple(response_coordinates)
    inactive=tuple(inactive_coordinates)
    analytic={scale_coordinate}
    if cabibbo_coordinate is not None:
        if cabibbo_coordinate==scale_coordinate or cabibbo_coordinate not in adapter.parameter_names:
            raise ValueError('The Cabibbo and overall scale must have separate registered coordinates')
        analytic.add(cabibbo_coordinate)
    if len(set(inactive))!=len(inactive) or set(inactive)&analytic or not set(inactive)<=set(adapter.free_parameters):
        raise ValueError('Branch-inactive coordinates must be distinct selected parameters')
    analytic.update(inactive)
    if not isinstance(adapter,PredictionAdapter) or adapter.coarse_prediction_kernel is None:
        raise ValueError('Paired source-qualified baseline kernels required')
    if (len(set(coordinates))!=len(coordinates) or set(coordinates)&analytic or
        set(coordinates)!=set(adapter.free_parameters)-analytic or
        not set(coordinates)<=set(adapter.parameter_names)):
        raise ValueError('Explicit selected response-coordinate order required')
    if set(column_floors)!=set(coordinates) or any(not math.isfinite(v) or v<=0. for v in column_floors.values()):
        raise ValueError('Every coordinate requires a positive physical column floor')
    if (len(correction_sizes)!=2 or any(type(n)is not int or n<1 for n in correction_sizes)
        or type(piece_size)is not int or piece_size<1 or
        not callable(correction_kernel) or not callable(baseline_column_kernel)):
        raise ValueError('Complete correction plan and paired column callbacks required')
    if set(provenance)!={'manifest','coarse_rule','fine_rule'} or any(
        not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v)
        for v in provenance.values()):
        raise ValueError('Verified source/runtime/two-rule SHA256 declarations required')
    if prepare_kernel is not None and not callable(prepare_kernel):
        raise ValueError('Optional source preparation must be callable')
    def raw(rule,kernel,size):
        def value(parameters,points):
            total=kernel(parameters,points).values[0]
            prepared=None if prepare_kernel is None else prepare_kernel(parameters,points,rule)
            for start in range(0,size,piece_size):
                stop=min(start+piece_size,size)
                payload=(correction_kernel(parameters,points,rule,start,stop) if prepare_kernel is None else
                         correction_kernel(parameters,points,rule,start,stop,prepared))
                total=total+payload[0]
            return total
        return value
    values={f.name:getattr(adapter,f.name) for f in fields(PredictionAdapter)}
    values.update(kernel=raw('fine',adapter.prediction_kernel,correction_sizes[1]),
                  coarse_kernel=raw('coarse',adapter.coarse_prediction_kernel,correction_sizes[0]))
    return CoulombMatrixPrediction(**values,response_coordinates=coordinates,
        column_floors=tuple(column_floors[k] for k in coordinates),scale_coordinate=scale_coordinate,
        cabibbo_coordinate=cabibbo_coordinate,inactive_coordinates=inactive,
        correction_kernel=correction_kernel,baseline_column_kernel=baseline_column_kernel,
        correction_sizes=tuple(correction_sizes),piece_size=piece_size,
        replay_provenance=tuple(sorted(provenance.items())),transpose_from_jacobian=True,prepare_kernel=prepare_kernel)


def serialize_packet(packet):
    """Produce a lossless JSON envelope with explicit array dtype and shape."""
    if (not isinstance(packet,dict) or set(packet)!={'identity','payload','payload_sha256'} or
        not isinstance(packet['payload'],(tuple,list)) or len(packet['payload'])!=4):
        raise ValueError('A complete identity-bearing packet is required')
    arrays=[]
    for field in packet['payload']:
        array=np.ascontiguousarray(np.asarray(field))
        if array.dtype.kind not in 'bifu':
            raise ValueError('Only real numeric replay arrays are supported')
        arrays.append(dict(dtype=array.dtype.str,shape=list(array.shape),data_hex=array.tobytes().hex()))
    return dict(schema_version=1,identity=packet['identity'],payload_sha256=packet['payload_sha256'],arrays=arrays)


def deserialize_packet(envelope):
    """Restore original bytes and dtypes before the model verifies the packet."""
    if (not isinstance(envelope,dict) or
        set(envelope)!={'schema_version','identity','payload_sha256','arrays'} or
        envelope['schema_version']!=1 or not isinstance(envelope['arrays'],list) or
        len(envelope['arrays'])!=4):
        raise ValueError('A complete typed replay envelope is required')
    arrays=[]
    for field in envelope['arrays']:
        if not isinstance(field,dict) or set(field)!={'dtype','shape','data_hex'}:
            raise ValueError('Array dtype, shape and bytes are required')
        dtype=np.dtype(field['dtype'])
        shape=field['shape']
        if (dtype.kind not in 'bifu' or not isinstance(shape,list) or
            any(type(n)is not int or n<0 for n in shape)):
            raise ValueError('Malformed real numeric replay array')
        data=bytes.fromhex(field['data_hex'])
        if len(data)!=math.prod(shape)*dtype.itemsize:
            raise ValueError('Replay dtype/shape byte length mismatch')
        arrays.append(np.frombuffer(data,dtype=dtype).reshape(shape).copy())
    return dict(identity=envelope['identity'],payload_sha256=envelope['payload_sha256'],payload=tuple(arrays))
