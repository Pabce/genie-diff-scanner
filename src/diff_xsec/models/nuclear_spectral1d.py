"""Exact native SF1d probability/removal wrapper with explicit measure scope.

The native sampler's 100-point envelope is too low for both pinned assets.
Only explicitly named public-probability projections are provided; native
sampler saturation is not silently promoted as a physics distribution.
"""
from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
from typing import NamedTuple
import hashlib
import jax
import jax.numpy as jnp
import numpy as np
from ..numerics import cubic
from .nuclear_general import resolve_removal_energy

ASSET_SHA={6:('b4975c9cd6629c099255aa5bd7e6d9f6a12c9d7310ade135077bf67cdb54e6f6','f22e3dc2fcd23901b52ecd18552fd92f288aae4e009a19a820cd924f2ca5b370'),26:('ef82c3ec0ecd85b6a64a2c9d2a1714636939fc836dce21c693f69b0c4960f5e7','f22e3dc2fcd23901b52ecd18552fd92f288aae4e009a19a820cd924f2ca5b370')}

class NativeSpline(NamedTuple):
    spline: object
    values: object

class Assets(NamedTuple):
    momentum: NativeSpline
    removal: NativeSpline

class Parameters(NamedTuple):
    cutoff: float=.65
    removal: float=.025

@dataclass(frozen=True)
class Spec:
    use_rfg_cutoff: bool=True
    use_rfg_removal: bool=False

class ShapeRule(NamedTuple):
    momentum: object
    removal: object
    weights: object
    normalization: object
    valid: object


def resolve(registry,target):
    """Resolve the inherited native registry, including first-isotope-by-Z.

    SF1d uses the same bounded isotope enumeration as LocalFGM, not BR's
    unrestricted map enumeration. The returned removal value stays live.
    """
    offset,key=resolve_removal_energy(registry,target,model='local')
    return (Parameters(jnp.asarray(registry['RFG-MomentumCutOff'],dtype=jnp.float64),
                       jnp.asarray(offset,dtype=jnp.float64)),
            Spec(bool(registry['UseRFGMomentumCutoff']),bool(registry['UseRFGRemovalE'])),
            {'cutoff':'RFG-MomentumCutOff','removal':key})


def load(momentum_path,removal_path,target):
    return load_bytes(Path(momentum_path).read_bytes(),Path(removal_path).read_bytes(),target)


def load_bytes(momentum_payload,removal_payload,target):
    """The native 1D selector is by Z, unlike exact-isotope 2D SpectralFunc."""
    if not jax.config.x64_enabled:raise RuntimeError('SF1d assets require JAX x64')
    if target.z not in ASSET_SHA:raise NotImplementedError('Native SF1d provides only Z=6 and Z=26 assets')
    result=[]
    for payload,digest in zip((momentum_payload,removal_payload),ASSET_SHA[target.z]):
        if not isinstance(payload,bytes):raise TypeError('Immutable SF1d bytes required')
        if hashlib.sha256(payload).hexdigest()!=digest:raise ValueError('SF1d asset hash mismatch')
        data=np.loadtxt(BytesIO(payload))
        if data.shape!=(40,2) or not np.all(np.isfinite(data)) or not np.all(np.diff(data[:,0])>0):raise ValueError('Invalid SF1d table')
        result.append(NativeSpline(cubic.not_a_knot(data[:,0],data[:,1]),jnp.asarray(data[:,1])))
    return Assets(*result)


def spline_value(asset,coordinate):
    """GENIE Spline::Evaluate, including its reversed right-zero ramp.

    Native TSpline3 FindX uses the previous interval at exact interior knots.
    Outside the closed knot range the wrapper returns zero, not extrapolation.
    """
    q=jnp.asarray(coordinate);x=asset.spline.knots;y=asset.values
    i=jnp.clip(jnp.searchsorted(x,q,side='left')-1,0,len(x)-2)
    left,right=y[i],y[i+1]
    left=jnp.where(q>=x[-1],y[-1],left);right=jnp.where(q<=x[0],y[0],right)
    zero_left=jnp.abs(left)<.001*jnp.finfo(jnp.float64).eps
    zero_right=jnp.abs(right)<.001*jnp.finfo(jnp.float64).eps
    # Source uses (q-x_left) for either one-zero-neighbor branch.
    ramp=jnp.where(zero_left,right,left)*(q-x[i])/(x[i+1]-x[i])
    value=jnp.where(zero_left&zero_right,0.,jnp.where(zero_left|zero_right,ramp,cubic.evaluate(asset.spline,q)))
    inside=(q>=x[0])&(q<=x[-1])
    return jnp.where(asset.spline.valid&jnp.isfinite(q),jnp.where(inside,value,0.),jnp.nan)


def probability(assets,p,momentum,spec):
    """Native public Prob(p,w): unnormalized shape; w is ignored upstream."""
    value=jnp.maximum(spline_value(assets.momentum,momentum),0.)
    valid=jnp.isfinite(momentum)
    if spec.use_rfg_cutoff:
        valid=valid&jnp.isfinite(p.cutoff)&(p.cutoff>0)
        value=jnp.where(momentum>p.cutoff,0.,value)
    return jnp.where(valid,value,jnp.nan)


def removal_energy(assets,p,momentum,spec):
    """Offset is already resolved by native first-isotope-by-Z/clamp rules."""
    if spec.use_rfg_removal:
        valid=jnp.isfinite(p.removal)&(p.removal>=0)&jnp.isfinite(momentum)
        return jnp.where(valid,p.removal+jnp.zeros_like(momentum),jnp.nan)
    return spline_value(assets.removal,momentum)


def public_shape_rule(assets,p,spec,rule,*,measure_profile):
    """Explicit normalized public-Prob projection, not the native sampler law.

    Callers must name this profile. The actual sampler uses a saturated
    acceptance ceiling and remains unavailable as a physics measure here.
    The pinned assets have nonnegative in-range shape; their positivity is
    checked independently in native qualification before using polynomial rules.
    """
    if measure_profile!='native_public_probability':
        raise NotImplementedError('SF1d native generated-state measure has an invalid rejection envelope')
    knots=assets.momentum.spline.knots;upper=p.cutoff if spec.use_rfg_cutoff else 1.
    widths=jnp.maximum(0.,jnp.minimum(knots[1:],upper)-knots[:-1])
    momentum=knots[:-1,None]+widths[:,None]*rule.nodes
    weights=widths[:,None]*rule.weights*probability(assets,p,momentum,spec)
    normalization=jnp.sum(weights);valid=jnp.all(jnp.isfinite(weights))&jnp.all(weights>=0)&(normalization>0)
    removal=removal_energy(assets,p,momentum,spec);valid=valid&jnp.all(jnp.isfinite(removal))
    return ShapeRule(momentum.reshape(-1),removal.reshape(-1),jnp.where(valid,weights/normalization,jnp.nan).reshape(-1),jnp.where(valid,normalization,jnp.nan),valid)


def public_shape_moments(assets,p,spec,rule,*,measure_profile):
    state=public_shape_rule(assets,p,spec,rule,measure_profile=measure_profile);k,w=state.momentum,state.removal
    return jnp.stack([jnp.dot(state.weights,value) for value in (jnp.ones_like(k),k,k*k,w,k*w,k*k*w)])


def derivative_domain(assets,p,spec,names):
    if set(names)-{'cutoff','removal'}:raise NotImplementedError('Unknown SF1d XML coordinate')
    if spec.use_rfg_cutoff:
        if not np.isfinite(p.cutoff) or p.cutoff<=float(assets.momentum.spline.knots[0]):raise ValueError('Empty/invalid public shape')
        if 'cutoff' in names and np.min(np.abs(np.asarray(assets.momentum.spline.knots)-p.cutoff))<1e-12:
            raise ValueError('Cutoff lies on a native spline/support boundary')
    if spec.use_rfg_removal and (not np.isfinite(p.removal) or p.removal<0):raise ValueError('Invalid resolved removal offset')
    if spec.use_rfg_removal and 'removal' in names and p.removal==0:raise ValueError('Native nonnegative removal-clamp boundary')
    return 'native public-probability profile only; sampler measure unqualified'
