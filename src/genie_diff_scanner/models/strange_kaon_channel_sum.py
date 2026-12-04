"""Component-first NN/NP/PP rows for the source-proven positive-neutrino list.

Inputs are explicit per-nucleus contributions from the same energy, target,
probe, constants and XML profile. This helper performs no physics dispatch and
adds no species or azimuth factor. External receipts establish that identity.
Prediction.total requires every fixed reaction row to have succeeded.
"""
import jax.numpy as jnp
from ..core.contracts import Prediction

REACTIONS=('NN','NP','PP')

def combine(components):
    """Preserve all component values, statuses and errors in the fixed order."""
    if set(components)!=set(REACTIONS):
        raise ValueError('All and only NN, NP and PP components are required')
    if any(any(field.shape!=(1,) for field in r) for r in components.values()):
        raise ValueError('One scalar prediction per explicit reaction is required')
    return Prediction(*(jnp.stack([getattr(components[k],field)[0] for k in REACTIONS])
                        for field in Prediction._fields))
