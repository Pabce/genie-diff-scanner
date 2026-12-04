"""Developing stationary nuclear MAID regular fresh per-resonance totals.

GENIE b230cbdd MAIDRESPXSec::XSec applies the hit-species count after its
elementary response. MAIDRESXSecFast::IntegrateDirect integrates that owning
dW dQ2 density. This composition requires the same stationary physical hit
and no-Pauli/no-fallback profile; it does not emulate cached native Integral.
"""
from ..core.contracts import Measure
from . import maid_integrals
from .maid_nuclear import _species, _scaled

MEASURE=Measure((),'GeV^-2','per_nucleus',kind='integral',
    support_description='Stationary physical-hit fresh MAIDW2 regular per-resonance total; no nuclear averaging')


def regular_total(parameters,res,provider,energy,*,target,hit,**options):
    """Raw regular fresh total with exactly one static nuclear species factor.

    The elementary sufficient-domain certificate, independent physical masses,
    all live XML boundaries and provider choices are inherited without change.
    Only the separately checked no-Pauli branch belongs to this profile.
    Invalid/unsupported child results remain unsuccessful and raw derivative
    status stays unqualified. The elementary error field is scaled, not replaced
    by a convergence certificate. No RS fallback or resonance sum is provided.
    """
    count=_species(target,hit)
    child=maid_integrals.regular_total(parameters,res,provider,energy,hit=hit,**options)
    scaled=_scaled(child,count)
    return maid_integrals.Result(*scaled,child.error*count)
