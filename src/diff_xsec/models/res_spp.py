"""Legacy SPP resonance composition, separate from native routing validity.

Pinned GENIE ReinSehgalSPPPXSec.cxx and Framework/Interaction/SppChannel.h;
GENIE Collaboration, Costas Andreopoulos and Igor Kakorin. The advertised
legacy algorithm is unresolved at construction/routing; this numerical helper
is not a qualified replacement for its no-skip cross section. Native cached
energy totals are a distinct algorithm, not this deterministic composition.
"""
import jax.numpy as jnp
from .res_weak import DELTA


def isospin_weight(channel,resonance):
    if isinstance(channel,bool) or not isinstance(channel,int) or not 1<=channel<=14:raise ValueError('SPP channel must be an integer from one to fourteen')
    if isinstance(resonance,bool) or not isinstance(resonance,int) or not 0<=resonance<18:raise ValueError('Invalid native resonance index')
    delta=DELTA[resonance]
    if channel in (1,8):return 1. if delta else 0.
    if channel in (2,4,6,9,11,13):return 2/3 if delta else 1/3
    return 1/3 if delta else 2/3


def compose(resonance_values,branching_ratios,*,channel,resonances=tuple(range(18)),selected_resonance=None):
    """Combine explicit child densities or totals; preserve selected-resonance rule.

    A selected, listed resonance bypasses branching and isospin weights exactly
    as native XSec does. An unlisted selection returns zero. The unselected
    branch sums the ordered configured list, weighted by PDG Nπ branching
    fractions and isospin coefficients. Child measure/status qualification
    remains the caller's responsibility; this helper does not repair routing.
    """
    isospin_weight(channel,0)
    for r in resonances:isospin_weight(channel,r)
    values=jnp.asarray(resonance_values);br=jnp.asarray(branching_ratios)
    if values.shape[-1:]!=(18,) or br.shape!=(18,):raise ValueError('Eighteen child values and PDG branching fractions required')
    if selected_resonance is not None:
        isospin_weight(channel,selected_resonance)
        return values[...,selected_resonance] if selected_resonance in resonances else jnp.zeros(values.shape[:-1],dtype=values.dtype)
    total=jnp.zeros(values.shape[:-1],dtype=values.dtype);valid=jnp.asarray(True)
    for r in resonances:
        total=total+values[...,r]*br[r]*isospin_weight(channel,r)
        valid=valid&jnp.isfinite(br[r])&(br[r]>=0)&jnp.isfinite(values[...,r])
    return jnp.where(valid,total,jnp.nan)
