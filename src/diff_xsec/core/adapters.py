"""Adapters preserve the current C12 result/fit implementation unchanged."""
import jax.numpy as jnp
from .contracts import Measure, Prediction, Status
from diff_xsec.models import tensor_em

C12_POINT_MEASURE = Measure(("Eprime", "costheta_l"), "nb/(GeV unit cosine)", "per_nucleus")


def c12_prediction(result):
    """Translate existing C12 statuses, retaining valid nonsmooth point values."""
    old = result.statuses
    value = jnp.full_like(old, Status.INVALID_INPUT)
    value = jnp.where((old == tensor_em.OK) | (old == tensor_em.NONSMOOTH), Status.OK, value)
    value = jnp.where(old == tensor_em.NONCONVERGED, Status.NONCONVERGED, value)
    gradient = jnp.where(old == tensor_em.NONSMOOTH, Status.UNDEFINED_DERIVATIVE, value)
    return Prediction(result.components, value, gradient, result.errors)
