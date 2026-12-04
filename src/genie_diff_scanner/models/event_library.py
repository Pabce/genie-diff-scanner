"""Total-only portable EvtLibPXSec graph provider, without ROOT at runtime.

Missing graphs retain a missing-asset status even though native Integral logs
and returns zero. The owning differential XSec aborts and is not a density.
There are no owning continuous XML controls: EventLibraryPath selects an asset.
"""
import jax.numpy as jnp
from ..core.contracts import Prediction,Status
from ..numerics.root_graph import evaluate


def total(graphs,energy,*,target_pdg,probe_pdg,current,graph_unit):
    """Return per-nucleus GeV⁻², with explicit native 1e-38 cm² conversion."""
    if type(target_pdg)is not int or target_pdg==0 or type(probe_pdg)is not int or probe_pdg==0:raise ValueError('Explicit target and probe PDG identities required')
    e,u=map(jnp.asarray,(energy,graph_unit))
    if e.ndim or u.ndim:raise ValueError('Scalar energy and conversion required')
    valid=jnp.isfinite(e)&(e>=0)&jnp.isfinite(u)&(u>0)
    if current not in ('CC','NC'):
        status=jnp.where(valid,Status.UNSUPPORTED,Status.INVALID_INPUT)
        return Prediction(jnp.asarray([jnp.nan]),status[None],status[None],jnp.asarray([jnp.nan]))
    probe=(14 if probe_pdg>0 else -14) if current=='NC'else probe_pdg
    graph=graphs.get((target_pdg,probe,current))
    if graph is None:
        status=jnp.where(valid,Status.MISSING_ASSET,Status.INVALID_INPUT)
        return Prediction(jnp.asarray([jnp.nan]),status[None],status[None],jnp.asarray([jnp.nan]))
    result=evaluate(graph,e);valid &= result.valid;value=result.value*u
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    gradient=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(result.knot,Status.UNDEFINED_DERIVATIVE,Status.UNQUALIFIED),status)
    return Prediction(jnp.where(valid,value,jnp.nan)[None],status[None],gradient[None],jnp.asarray([jnp.nan]))


def differential(*args,**kwargs):
    raise NotImplementedError('Native EvtLibPXSec has no differential density; its XSec aborts')
