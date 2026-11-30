"""Checked continuous-vertex columns for the correlated Nieves compiler.

Operands are complete independently normalized coarse/fine means, endpoint
responses, coefficient and four value statuses. No endpoint-root AD is used.
"""
from dataclasses import dataclass, replace, asdict, fields
import hashlib
import json
import numpy as np
import jax.numpy as jnp

from .prediction_adapter import PredictionAdapter


def digest(fields):
    h=hashlib.sha256()
    for value in fields:
        a=np.ascontiguousarray(np.asarray(value))
        h.update(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class CorrelatedVertexPrediction(PredictionAdapter):
    base: object = None
    coordinate: str = ''
    operand_kernel: object = None
    domain: object = None
    source_sha256: str = ''
    runtime_sha256: str = ''
    owning_mean_index: int = 0
    manifest_identity: str = ''
    executor: object = None

    def __getattr__(self,name): return getattr(object.__getattribute__(self,'base'),name)

    def with_piece_executor(self,*args,**kwargs):
        return replace(self,base=self.base.with_piece_executor(*args,**kwargs))

    def with_operand_executor(self,executor,*,source_sha256=None,runtime_sha256=None):
        """Attach only packets backed by caller-verified complete identities."""
        if not callable(executor):raise ValueError('Complete operand executor required')
        source=self.source_sha256 if source_sha256 is None else source_sha256
        runtime=self.runtime_sha256 if runtime_sha256 is None else runtime_sha256
        for value in (source,runtime):_verified_digest(value)
        return replace(self,executor=executor,source_sha256=source,runtime_sha256=runtime)

    def _identity(self,p,x):
        metadata=(self.manifest_identity,asdict(self.base.interaction),self.base.algorithm,self.base.configuration,
                  self.base.observable,self.base.point_coordinates,self.source_sha256,self.runtime_sha256,self.free_parameters)
        h=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode())
        for k in sorted(p): h.update(k.encode());h.update(digest((p[k],)).encode())
        h.update(digest((x,)).encode());return h.hexdigest()

    def evaluate(self,p,x):
        result=self.base.evaluate(p,x)
        regular=jnp.asarray(self.domain(p,jnp.asarray(x,dtype=jnp.float64)),dtype=bool)
        gradient=jnp.where((result.gradient_status<=1)&~regular,7,result.gradient_status)
        return result._replace(gradient_status=gradient)

    def _prediction(self,p,x): return self.evaluate(p,x)

    def _column(self,p,x,owning_rate):
        x=jnp.asarray(x,dtype=jnp.float64)
        if not bool(jnp.all(self.domain(p,x))): raise ValueError('Unqualified continuous-vertex source domain')
        if self.executor is None:
            payload=self.operand_kernel(p,x)
        else:
            identity=self._identity(p,x)
            def evaluate():
                payload=self.operand_kernel(p,x)
                return dict(identity=identity,payload=payload,payload_sha256=digest(payload))
            packet=self.executor(evaluate,p,x)
            if (set(packet)!={'identity','payload','payload_sha256'} or packet['identity']!=identity
                    or packet['payload_sha256']!=digest(packet['payload'])):
                raise ValueError('Stale or corrupt complete vertex operands')
            payload=packet['payload']
        if len(payload)!=7: raise ValueError('Both means, endpoints, factor, per-operand statuses and coefficient domain required')
        low,high,edge_low,edge_high,factor,flags,coefficient_good=map(jnp.asarray,payload)
        n=x.shape[0]
        if any(a.shape!=(n,) for a in (low,high,edge_low,edge_high,factor)) or flags.shape!=(n,4) or coefficient_good.shape!=(n,):
            raise ValueError('Incomplete ordered vertex operands')
        if (not jnp.issubdtype(flags.dtype,jnp.integer) or not bool(jnp.all((flags>=0)&(flags<=1)))
                or not bool(jnp.all(jnp.isfinite(jnp.stack((low,high,edge_low,edge_high,factor)))
                                     & (jnp.stack((low,high,edge_low,edge_high,factor))>=0)))):
            raise ValueError('Invalid vertex operand or status')
        operands=jnp.stack((low,high,edge_low,edge_high),axis=1)
        if (not jnp.issubdtype(coefficient_good.dtype,jnp.bool_) or not bool(jnp.all(coefficient_good))
                or not bool(jnp.all((flags!=1)|(operands==0.)))):
            raise ValueError('Physical-zero inconsistency or invalid vertex coefficient domain')
        owning_rate=jnp.asarray(owning_rate)
        if owning_rate.shape!=(n,) or not bool(jnp.all(jnp.isfinite(owning_rate))):
            raise ValueError('Invalid associated owning prediction')
        associated=(low,high)[self.owning_mean_index]
        # Both derive from the same normalized rule. Permit only floating
        # reduction roundoff (16 binary64 eps), never scientific tolerance.
        bound=16*jnp.finfo(jnp.float64).eps*jnp.abs(owning_rate)
        if not bool(jnp.all(jnp.abs(associated-owning_rate)<=bound)):
            raise ValueError('Refined mean is not associated with the actual owning prediction')
        a=factor*(edge_high-high);b=factor*(edge_low-low)
        tolerance=min(self.base.numerics.relative_tolerance,3e-7)
        if not bool(jnp.all((factor>0)&jnp.isfinite(a)&jnp.isfinite(b)
                           &(jnp.abs(a-b)<=tolerance*jnp.abs(a))
                           &(factor*jnp.abs(high-low)<=tolerance*jnp.abs(a))
                           &(factor*jnp.abs(edge_high-edge_low)<=tolerance*jnp.abs(a)))):
            raise ValueError('Endpoint-minus-mean vertex column did not converge')
        # Independent source normalization refinement is required as well.
        if not bool(jnp.all(jnp.abs(high-low)<=min(self.base.numerics.relative_tolerance,3e-6)*jnp.abs(high)
                           +self.base.numerics.absolute_tolerance)):
            raise ValueError('Whole normalized vertex mean did not converge')
        return a

    def jacobian(self,p,x):
        rate,old=self.base._checked_columns(p,x)
        column=self._column(p,x,rate)
        columns={k:old[:,i] for i,k in enumerate(self.base.free_parameters)}
        columns[self.coordinate]=column
        return jnp.stack([columns[k] for k in self.free_parameters],axis=1)

    def jvp(self,p,x,v):
        v=jnp.asarray(v,dtype=jnp.float64)
        if v.shape!=(len(self.free_parameters),) or not bool(jnp.all(jnp.isfinite(v))):raise ValueError('Invalid direction')
        old_direction=jnp.stack([v[self.free_parameters.index(k)] for k in self.base.free_parameters]) if self.base.free_parameters else jnp.zeros((0,))
        rate,old=self.base.jvp(p,x,old_direction)
        column=self._column(p,x,rate)
        return rate,old+column*v[self.free_parameters.index(self.coordinate)]

    def vjp(self,p,x,u):
        u=jnp.asarray(u,dtype=jnp.float64)
        rate,old=self.base.vjp(p,x,u) # retains all original product/refinement gates
        column=self._column(p,x,rate)
        columns={k:old[i] for i,k in enumerate(self.base.free_parameters)}
        columns[self.coordinate]=u@column
        return rate,jnp.stack([columns[k] for k in self.free_parameters])


def _verified_digest(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Verified source/runtime/manifest SHA256 required')


def with_vertex_column(base,*,coordinate,operand_kernel,domain,manifest_identity,
                       source_sha256='',runtime_sha256='',free_parameters=None,owning_mean_index=0):
    if coordinate in base.free_parameters or not callable(operand_kernel) or not callable(domain):
        raise ValueError('Distinct explicit vertex coordinate and live source domain required')
    _verified_digest(manifest_identity)
    # Normal evaluation uses live pure kernels and does no host/runtime hash
    # walk. Persisted packets require both identities when their executor is attached.
    for value in (source_sha256,runtime_sha256):
        if value:_verified_digest(value)
    selected=tuple((*base.free_parameters,coordinate) if free_parameters is None else free_parameters)
    if len(set(selected))!=len(selected) or set(selected)!=set((*base.free_parameters,coordinate)) or owning_mean_index not in (0,1):
        raise ValueError('Explicit ordered source-associated vertex composition required')
    values={f.name:getattr(base,f.name) for f in fields(PredictionAdapter)}
    values['free_parameters']=selected
    return CorrelatedVertexPrediction(**values,base=base,coordinate=coordinate,operand_kernel=operand_kernel,domain=domain,
        source_sha256=source_sha256,runtime_sha256=runtime_sha256,owning_mean_index=owning_mean_index,manifest_identity=manifest_identity)


def connect_vertex(base,*,manifest,declaration,resolved,template,spec,physics,hbarc,
                   controls,source_rule,source_orders,requested):
    """Validate explicit independent quadratures before exposing vertex R0."""
    required={'means','endpoints','piece_size','coefficient','endpoint_partition'}
    if not isinstance(declaration,dict) or set(declaration)!=required:
        raise ValueError('Explicit complete correlated vertex settings required')
    if declaration['coefficient']!='unclipped_density_leibniz' or declaration['endpoint_partition']!='negative_fermi_witness_v1':
        raise ValueError('Select the reviewed continuous-density and value-only endpoint methods')
    means=[];endpoints=[]
    for kind,fields,rows in (('means',{'radius','central','momentum'},means),('endpoints',{'momentum','angular'},endpoints)):
        data=declaration[kind]
        if not isinstance(data,dict) or set(data)!={'coarse','fine'}:raise ValueError('Both independent vertex quadratures required')
        for name in ('coarse','fine'):
            row=data[name]
            if not isinstance(row,dict) or set(row)!=fields:raise ValueError('Complete vertex quadrature axes required')
            keys=('radius','central','momentum') if kind=='means' else ('momentum','angular')
            values=tuple(row[k] for k in keys)
            if any(type(v) is not int or v<1 for v in values):raise ValueError('Positive integer vertex quadrature axes required')
            rows.append(values)
    if (means[0]!=tuple(source_orders[1]) or means[1][2]!=means[0][2]
            or means[1][0]<=means[0][0] or means[1][1]<=means[0][1]
            or any(a>=b for a,b in zip(endpoints[0],endpoints[1],strict=True))
            or min(e[0] for e in endpoints)<3 or min(e[1] for e in endpoints)<32
            or type(declaration['piece_size']) is not int or declaration['piece_size']<1):
        raise ValueError('Associate the original fine mean and independently refine radius/endpoints')
    coordinate=controls['vertex_r0']
    if coordinate not in requested:return base
    # The endpoint identity holds the response fixed. A second active control
    # sharing this coordinate needs its own response term, not a vertex-only
    # derivative. A shared vertex/Coulomb R0 is harmless only because this
    # source profile already forbids Coulomb response.
    if coordinate in {controls['qvalue_shift'],controls['influence_cutoff'],controls['coulomb_scale']}:
        raise ValueError('Vertex R0 must be independent of other active response controls')
    from .nieves_correlated_vertex_kernel import build_operands
    selected_physics={key:physics[key] for key in ('initial_mass','final_mass','lepton_mass','gf','pion_mass','q2_min')}
    kernel=build_operands(resolved=resolved,template=template,spec=spec,physics=selected_physics,hbarc=hbarc,
        mean_orders=tuple(means),endpoint_orders=tuple(endpoints),state_panels=source_rule['state_panels'],
        transfer_orders=tuple(source_rule['transfer_orders']),atom_rule=source_rule['atom_rule'],piece_size=declaration['piece_size'],
        radius_coordinate=coordinate,shift_coordinate=controls['qvalue_shift'],influence_coordinate=controls['influence_cutoff'])
    identity=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    return with_vertex_column(base,coordinate=coordinate,operand_kernel=kernel,domain=kernel.coefficient_domain,
                              manifest_identity=identity,free_parameters=requested,owning_mean_index=0)
