"""Native normalization and composition semantics, without tune-closure inference.

These operators preserve child status and resolved native identity. They do not
supply missing child models, interpret a normalization channel as a spectrum,
or infer Interaction.AsString() from a coarse process name.
"""
from dataclasses import dataclass
from types import MappingProxyType
import jax.numpy as jnp
from ..core.contracts import Prediction,Status,Target


def norm_prediction(parameters,*,target):
    """NormXSec's identical XSec/Integral return, in native GeV^-2 units.

    Native XSec ignores the requested measure. This is a normalization-channel
    return, not a differential density that may be integrated over a bin.
    """
    if set(parameters)!={'NormScale'}:raise ValueError('Exact NormScale input required')
    if not isinstance(target,Target):raise TypeError('Explicit target required')
    # Literal native Target(PDG): only ion encoding initializes A. A bare
    # proton/neutron PDG leaves native A=0, unlike the typed physical Target.
    native_a=target.A if target.kind=='nucleus' else 0
    scale=jnp.asarray(parameters['NormScale'])
    if scale.ndim!=0:raise ValueError('NormScale is a scalar XML leaf')
    value=native_a*scale*1e-11
    valid=jnp.isfinite(scale)&jnp.isfinite(value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],
        jnp.where(valid,Status.UNQUALIFIED,Status.INVALID_INPUT)[None],jnp.asarray([0.]))


def linear_coefficients(coefficients,*,normalise):
    """Sequential native coefficient normalization, including signed weights."""
    if type(normalise) is not bool:raise TypeError('Normalise is discrete')
    c=jnp.asarray(coefficients)
    if c.ndim!=1:raise ValueError('One-dimensional coefficient vector required')
    total=jnp.asarray(0.,dtype=c.dtype)
    for x in c:total=total+x
    valid=jnp.all(jnp.isfinite(c))
    if normalise:
        valid &= jnp.isfinite(total)&(total!=0)
        c=c/jnp.where(valid,total,1.)
    valid &= jnp.all(jnp.isfinite(c))
    return c,valid


def linear_valid_process(child_valid_process):
    """Native validity requires every child, even at zero coefficient."""
    flags=jnp.asarray(child_valid_process,dtype=bool)
    if flags.ndim==0:raise ValueError('One process flag per child required')
    return jnp.all(flags,axis=0)


def linear_prediction(coefficients,children,*,normalise,integral=False,kinematic_support=None,output_shape=(1,)):
    """Native ordered sum with strict child failure propagation.

    Differential calls skip children only when their actual ValidKinematics
    predicate is false. Integrals call every child. A zero weight does not hide
    a failed child. Kinematic masks are part of the child physics: gradients
    across changing support require the child's separate boundary treatment.
    """
    if type(integral) is not bool:raise TypeError('Integral selector is discrete')
    children=tuple(children);c,valid=linear_coefficients(coefficients,normalise=normalise)
    if len(children)!=len(c) or not all(isinstance(x,Prediction) for x in children):
        raise ValueError('Exactly one Prediction per coefficient required')
    if not children:
        if not isinstance(output_shape,tuple) or not output_shape or any(type(n) is not int or n<0 for n in output_shape) or output_shape[0]==0:raise ValueError('Explicit empty-sum output shape required')
        if integral and kinematic_support is not None:raise ValueError('Native Integral does not apply an external kinematic mask')
        if not integral and kinematic_support is not None and jnp.asarray(kinematic_support).shape!=(0,)+output_shape:raise ValueError('Empty support shape mismatch')
        value=jnp.zeros(output_shape,dtype=c.dtype)
        status=jnp.full(output_shape,jnp.where(valid,Status.PHYSICAL_ZERO,Status.INVALID_INPUT),dtype=jnp.int32)
        return Prediction(jnp.where(valid,value,jnp.nan),status,status,jnp.zeros_like(value))
    shape=children[0].values.shape
    if not shape or shape[0]==0:raise ValueError('Child Prediction needs a nonempty component axis')
    if any(any(getattr(x,k).shape!=shape for k in Prediction._fields) for x in children):
        raise ValueError('All child values/statuses/errors must share coordinates and shape')
    if integral:
        if kinematic_support is not None:raise ValueError('Native Integral does not apply an external kinematic mask')
        support=jnp.ones((len(c),)+shape,dtype=bool)
    else:
        if kinematic_support is None:raise ValueError('Actual child ValidKinematics flags required')
        support=jnp.asarray(kinematic_support,dtype=bool)
        if support.shape!=(len(c),)+shape:raise ValueError('Child kinematic flags must match child values')
    value=jnp.zeros_like(children[0].values);errors=jnp.zeros_like(value)
    vs=jnp.zeros(shape,dtype=jnp.int32);gs=jnp.zeros_like(vs)
    for i,child in enumerate(children):
        active=support[i];consistent=(child.value_status!=Status.PHYSICAL_ZERO)|(child.values==0)
        child_vs=jnp.where(jnp.isfinite(child.values)&consistent,child.value_status,jnp.maximum(child.value_status,Status.INVALID_INPUT))
        child_vs=jnp.where(child_vs==Status.PHYSICAL_ZERO,Status.OK,child_vs)
        vs=jnp.maximum(vs,jnp.where(active,child_vs,Status.OK))
        gs=jnp.maximum(gs,jnp.where(active,child.gradient_status,Status.OK))
        value=value+jnp.where(active,child.values,0.)*c[i]
        errors=errors+jnp.abs(c[i])*jnp.where(active,child.errors,0.)
    valid_value=valid&jnp.isfinite(value)
    vs=jnp.where(valid,vs,Status.INVALID_INPUT)
    vs=jnp.where(jnp.isfinite(value),vs,jnp.maximum(vs,Status.INVALID_INPUT))
    vs=jnp.where((vs<=Status.PHYSICAL_ZERO)&(value==0),Status.PHYSICAL_ZERO,vs)
    gs=jnp.where(valid_value,gs,jnp.maximum(gs,Status.INVALID_INPUT))
    return Prediction(jnp.where(valid_value,value,jnp.nan),vs,gs,errors)


@dataclass(frozen=True)
class HybridRoute:
    child_identity: tuple[str,...] | None
    measure: str
    matched_registry_key: str | None
    native_missing_zero: bool


@dataclass(frozen=True)
class HybridDispatch:
    """Exact resolved registry routes and native factory identities.

    In factory mode, equal algorithm/configuration pairs denote one pointer.
    Owned mode requires a third instance token to distinguish same-ID clones.
    The native cache lookup/insertion spelling mismatch changes lookup cost,
    not this immutable routing result. Missing routing is exposed, so a tune
    cannot silently certify a zero from a missing algorithm.
    """
    routes: object
    default_identity: tuple[str,...] | None = None
    ownership: str = 'factory'

    def __post_init__(self):
        routes=dict(self.routes)
        if self.ownership not in {'factory','owned'}:raise ValueError('Explicit native pointer ownership policy required')
        size=2 if self.ownership=='factory' else 3
        def check(v):return isinstance(v,tuple) and len(v)==size and all(isinstance(x,str) and x for x in v)
        if self.default_identity is not None and not check(self.default_identity):raise ValueError('Explicit default factory identity required')
        if any(not isinstance(k,str) or not k.startswith('XSecAlg@Interaction=') or not k[len('XSecAlg@Interaction='):] or not check(v) for k,v in routes.items()):
            raise ValueError('Exact native registry interaction keys and factory identities required')
        object.__setattr__(self,'routes',MappingProxyType(routes))

    def select(self,native_interaction,requested_measure,*,integral=False):
        if not isinstance(native_interaction,str) or not native_interaction:raise ValueError('Exact nonempty Interaction.AsString required')
        if not isinstance(requested_measure,str) or not requested_measure:raise ValueError('Explicit requested native measure required')
        if type(integral) is not bool:raise TypeError('Integral selector is discrete')
        key='XSecAlg@Interaction='+native_interaction
        child=self.routes.get(key,self.default_identity)
        measure='total' if integral else requested_measure if child==self.default_identity else 'kPSQ2fE'
        return HybridRoute(child,measure,key if key in self.routes else None,child is None)


def hybrid_valid_process(route,child_valid_process=None,*,skip_process_check=False):
    """Native skip bit precedes routing availability and selected validity."""
    if not isinstance(route,HybridRoute):raise TypeError('Resolved HybridRoute required')
    if type(skip_process_check) is not bool:raise TypeError('Skip-process selector is discrete')
    if skip_process_check:return jnp.asarray(True)
    if route.native_missing_zero:return jnp.asarray(False)
    if child_valid_process is None:raise ValueError('Selected child process validity required')
    return jnp.asarray(child_valid_process,dtype=bool)
