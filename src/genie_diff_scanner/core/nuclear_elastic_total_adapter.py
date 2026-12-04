"""Checked grouped operators shared by nuclear elastic projections and totals."""
from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp

from .contracts import Prediction
from .prediction_adapter import PredictionAdapter


@dataclass(frozen=True)
class _GroupedElasticTotalPrediction(PredictionAdapter):
    """Bound memory with sequential columns; check all before contraction."""

    derivative_groups: tuple = ()
    derivative_kernels: tuple = field(default=(),repr=False,compare=False)
    raw_value_kernels: tuple = field(default=(),repr=False,compare=False)
    raw_ff_value_kernels: tuple = field(default=(),repr=False,compare=False)
    piece_executor: object = field(default=None,repr=False,compare=False)

    vjp_method = 'checked_grouped_forward_transpose'
    jvp_method = 'checked_complete_grouped_forward_matrix'

    def with_piece_executor(self,execute):
        """Use exact resumable raw pieces; the library retains every gate.

        execute((kind,rule,index,count),kernel,parameters,points) returns the
        exact provided raw kernel. Caches must verify source/runtime/manifest,
        assets, rules, selected coordinates, all parameter values and points.
        Exceptions propagate. The original pure kernels remain available;
        this optional executor is a host-side scheduling interface.
        """
        if not callable(execute):
            raise TypeError('A callable exact piece executor is required')
        if len(self.derivative_kernels)!=2 or len(self.raw_value_kernels)!=2:
            raise ValueError('Complete paired value/derivative partitions required')
        return replace(self,piece_executor=execute)

    def _execute(self,kind,rule,index,count,kernel,p,x):
        value=(kernel(p,x) if self.piece_executor is None else
               self.piece_executor((kind,rule,index,count),kernel,p,x))
        if kind=='value':
            if not isinstance(value,Prediction) or any(jnp.shape(v)!=(1,len(x)) for v in value):
                raise ValueError('Exact value piece must preserve Prediction shape')
        elif jnp.shape(value)!=(len(x),len(self.derivative_groups[index])):
            raise ValueError('Exact derivative piece must preserve row/column shape')
        return value

    def _prediction(self,p,x):
        if self.piece_executor is None:
            return super()._prediction(p,x)
        coarse,fine=self.raw_value_kernels
        a=self._execute('value','fine',0,1,fine,p,x)
        b=None if coarse is None else self._execute('value','coarse',0,1,coarse,p,x)
        return self._qualify_predictions(a,b,p,x)

    def _checked_forward(self,parameters,points):
        fn,selected,coarse=self._selected(parameters,points)
        if self.derivative_kernels:
            p,x=self._validate(parameters,points)
            value=self._execute('value','fine',0,1,self.raw_value_kernels[1],p,x).total
            count=len(self.derivative_groups)
            matrices=[]
            for side,kernels in zip(('coarse','fine'),self.derivative_kernels):
                if kernels is None:
                    matrices.append(None);continue
                columns={}
                for index,(names,kernel) in enumerate(zip(self.derivative_groups,kernels,strict=True)):
                    block=self._execute('derivative',side,index,count,kernel,p,x)
                    for column,name in enumerate(names):columns[name]=block[:,column]
                matrices.append(jnp.stack([columns[name] for name in self.free_parameters],axis=1)
                    if self.free_parameters else jnp.zeros((len(x),0),dtype=jnp.float64))
            other,fine=matrices
            return value,self._checked_derivative(fine,other),other
        value=fn(selected)
        directions=jnp.eye(len(self.free_parameters),dtype=jnp.float64)
        def matrix(kernel):
            if not self.free_parameters:
                return jnp.zeros((value.size,0),dtype=jnp.float64)
            return jax.lax.map(lambda d:jax.jvp(kernel,(selected,),(d,))[1],directions).T
        fine=matrix(fn)
        other=matrix(coarse) if coarse is not None else None
        return value,self._checked_derivative(fine,other),other

    def jacobian(self,parameters,points):
        return self._checked_forward(parameters,points)[1]

    def jvp(self,parameters,points,direction):
        direction=jnp.asarray(direction,dtype=jnp.float64)
        if direction.shape!=(len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(direction))):
            raise ValueError('JVP direction must match selected coordinates')
        value,matrix,other=self._checked_forward(parameters,points)
        result=matrix@direction
        return value,self._checked_derivative(result,other@direction if other is not None else None)

    def vjp(self,parameters,points,cotangent):
        cotangent=jnp.asarray(cotangent,dtype=jnp.float64)
        value,matrix,other=self._checked_forward(parameters,points)
        if cotangent.shape!=value.shape or not bool(jnp.all(jnp.isfinite(cotangent))):
            raise ValueError('VJP cotangent must match prediction points')
        result=cotangent@matrix
        return value,self._checked_derivative(result,cotangent@other if other is not None else None)


def grouped_total_model(model,state_fields,ff_kernels=None,*,auxiliary_prediction=True):
    """Keep geometry AD out of form-factor-only batches, without freezing it."""
    names=model.free_parameters
    state=tuple(name for name in names if name in state_fields or name.endswith('BBA03-Q2Max'))
    ordinary=tuple(name for name in names if name not in state)
    groups=tuple(ordinary[start:start+12] for start in range(0,len(ordinary),12))+tuple((name,) for name in state)
    def derivatives(kernel,ff_kernel):
        if kernel is None:return None
        def one(group):
            numerical=ff_kernel if ff_kernel is not None and not set(group)&set(state) else kernel
            def with_prediction(p,x):
                vector=jnp.asarray([p[name] for name in group],dtype=jnp.float64)
                def selected(v):
                    local=dict(p);local.update(zip(group,v))
                    response=numerical(local,x)
                    return response.total,response
                return jax.jacfwd(selected,has_aux=True)(vector)
            if not auxiliary_prediction:
                def derivative(p,x):
                    vector=jnp.asarray([p[name] for name in group],dtype=jnp.float64)
                    def selected(v):
                        local=dict(p);local.update(zip(group,v))
                        return numerical(local,x).total
                    return jax.jacfwd(selected)(vector)
                return jax.jit(derivative)
            compiled=jax.jit(with_prediction)
            def at(p,x):
                return compiled(p,x)[0]
            at.with_prediction=compiled
            return at
        return tuple(one(group) for group in groups)
    values=(model.coarse_prediction_kernel,model.prediction_kernel)
    return _GroupedElasticTotalPrediction(**vars(model),derivative_groups=groups,
        derivative_kernels=tuple(derivatives(kernel,None if ff_kernels is None else ff_kernels[index]) for index,kernel in enumerate(values)),raw_value_kernels=values,raw_ff_value_kernels=() if ff_kernels is None else ff_kernels)
