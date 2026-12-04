"""Stationary nuclear outgoing-lepton MAID density, without a state fold.

GENIE b230cbdd MAIDRESPXSec::XSec and KineUtils::Jacobian; GENIE Collaboration.
One static species factor multiplies the unchanged free outgoing density. Its
physical incident/final/hit masses remain independent of XML fit/provider masses.
Ordinary and named RS helicity providers are explicit; RS fallback is separate.
"""
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Measure
from . import maid_projection
from .maid_nuclear import _species,_scaled

MEASURE=Measure(('Eprime','costheta_l'),'GeV^-3','per_nucleus',
                support_description='stationary physical hit, no momentum or binding average')


def outgoing_density(parameters,res,provider,energy,eprime,cosine,*,target,hit,**kwargs):
    """Raw d²sigma/dEprime dcos per nucleus; divide by2pi for per steradian.

    The selected child preserves missing-provider zeros, invalid geometry and
    unsupported response status. No derivative/quad certificate is granted by
    counting. This wrapper does not select or evaluate a fallback algorithm.
    """
    count=_species(target,hit)
    child=maid_projection.outgoing_density(parameters,res,provider,energy,eprime,
                                           cosine,hit=hit,**kwargs)
    scaled=_scaled(child,count)
    return maid_projection.Result(scaled.value,scaled.value_status,
                                  scaled.gradient_status,jnp.full_like(scaled.value,jnp.nan))
