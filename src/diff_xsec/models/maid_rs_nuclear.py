"""Stationary nuclear MAID with explicit RSOriginal/P33 helicity providers.

GENIE b230cbdd MAIDRESPXSec::XSec (GENIE Collaboration) applies one hit-species
count after its elementary response. This wrapper preserves the sealed free
provider, physical hit mass and native support. It is not a nuclear-state fold,
Pauli-blocked response, RS fallback or an owning-total implementation.
"""
from . import maid_rs_xsec
from .maid_nuclear import MEASURE,Result,_species,_scaled


def density(parameters,res,provider,energy,w,q2,*,target,hit,**kwargs):
    """Raw d²sigma/dW dQ² per nucleus with one static species multiplier.

    Provider source and Q convention are mandatory through the elementary
    API. Unsupported child states remain unsupported; multiplication does not
    qualify raw gradients. Physical stationary masses are explicit constants.
    """
    count=_species(target,hit)
    child=maid_rs_xsec.density(parameters,res,provider,energy,w,q2,hit=hit,**kwargs)
    return _scaled(child,count)
