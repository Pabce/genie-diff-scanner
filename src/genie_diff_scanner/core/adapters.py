"""Adapters preserve the current C12 result/fit implementation unchanged."""
import jax.numpy as jnp
from .contracts import Measure, Prediction, Status
from genie_diff_scanner.models import tensor_em

C12_POINT_MEASURE = Measure(("Eprime", "costheta_l"), "nb/(GeV unit cosine)", "per_nucleus")
FREE_ELASTIC_Q2_MEASURE = Measure(("Q2",), "nb/GeV^2", "per_nucleon")
CONDITIONAL_MOMENTUM_MEASURE = Measure(("momentum_bin",), "1", "probability", kind="integral",
                                     support_description="conditional on target, hit species and radius")


def c12_prediction(result):
    """Translate existing C12 statuses, retaining valid nonsmooth point values."""
    old = result.statuses
    value = jnp.full_like(old, Status.INVALID_INPUT)
    value = jnp.where((old == tensor_em.OK) | (old == tensor_em.NONSMOOTH), Status.OK, value)
    value = jnp.where(old == tensor_em.NONCONVERGED, Status.NONCONVERGED, value)
    gradient = jnp.where(old == tensor_em.NONSMOOTH, Status.UNDEFINED_DERIVATIVE, value)
    return Prediction(result.components, value, gradient, result.errors)


def nuclear_histogram_prediction(histogram):
    """One component whose entries are conditional bin probabilities.

    This does not promote a radial fold or assert a smooth histogram topology.
    Derivative-domain checks remain mandatory before a derivative is accepted.
    """
    values = jnp.atleast_2d(histogram.masses)
    status = jnp.where(histogram.valid & jnp.isfinite(values), Status.OK, Status.INVALID_INPUT)
    return Prediction(values, status, jnp.full_like(status, Status.UNQUALIFIED), jnp.zeros_like(values))


def free_elastic_q2_prediction(energy, q2, mass, form_factors, *, proton, alpha,
                               scale=1., q2_min=.02, lepton_mass=.0005109989461):
    """Ordinary 1D free-target density, not a 2D outgoing-lepton point density.

    Native no-skip free targets retain scale. Boundary and parameter derivatives
    are not certified by this value adapter; they require family qualification.
    """
    from genie_diff_scanner.models.free_elastic import rosenbluth_dq2
    density = rosenbluth_dq2(energy, q2, mass, form_factors,
                            proton=proton, alpha=alpha, scale=scale, q2_min=q2_min,
                            lepton_mass=lepton_mass)
    cut_valid = jnp.isfinite(q2_min) & (q2_min > 0)
    # Do not let a cut hide malformed physical inputs or unsupported parameters.
    value = jnp.where(cut_valid & jnp.isfinite(density),
                      jnp.where(q2 < q2_min, 0., density)*tensor_em.GEV2_TO_NB, jnp.nan)
    value = jnp.atleast_1d(value)[None, ...]
    status = jnp.where(~jnp.isfinite(value), Status.INVALID_INPUT,
                        jnp.where(value == 0, Status.PHYSICAL_ZERO, Status.OK))
    return Prediction(value, status, jnp.full_like(status, Status.UNQUALIFIED), jnp.zeros_like(value))
