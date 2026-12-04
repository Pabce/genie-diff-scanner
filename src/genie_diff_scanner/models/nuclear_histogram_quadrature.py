"""Live Gaussian quadrature for a finite uniform-bin nuclear measure.

The histogram is the exact model measure. The returned finite rule is a
numerical approximation for general integrands, exact for polynomials through
degree 2*order-1 in exact arithmetic. It neither fits nor changes a density.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import nuclear_general as n, nuclear_radial as radial


class HistogramRule(NamedTuple):
    nodes: object
    weights: object
    normalization: object
    valid: object


def uniform_bins(low, high, masses, *, order=16, fixed_support=False):
    """Compress the specified uniform-bin measure into a live Gaussian rule.

    Bins may be disjoint; zero-mass empty bins are allowed. The sum of the
    input masses is preserved, not silently set to one. Positive mass in a
    zero-width bin is invalid rather than converted into a point atom.

    A per-bin order-n Legendre rule gives the exact moments required by the
    n-step Stieltjes recurrence. The Jacobi matrix's eigenvalues and first
    eigenvector components give the final nodes and weights. Every operation
    remains live under AD. Measure topology restrictions belong to the caller;
    this numerical constructor does not certify a model derivative domain.
    With fixed_support, a zero mass is an identically zero term on the open
    parameter cell. This option must not be used for a derivative that
    turns on a previously empty bin.
    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 2:
        raise ValueError('Gaussian order must be an integer >= 2')
    low, high, masses = (jnp.asarray(x, dtype=jnp.float64) for x in (low, high, masses))
    if low.ndim != 1 or low.size == 0 or low.shape != high.shape or low.shape != masses.shape:
        raise ValueError('Bin endpoints and masses must be matching nonempty vectors')
    low, high, masses = jax.lax.optimization_barrier((low, high, masses))
    total = jnp.sum(masses)
    finite = jnp.all(jnp.isfinite(low) & jnp.isfinite(high) & jnp.isfinite(masses))
    valid = finite & jnp.all((high >= low) & (masses >= 0) & ((masses == 0) | (high > low)))
    valid = valid & jnp.isfinite(total) & (total > 0)
    left = jnp.min(jnp.where(masses > 0, low, jnp.inf))
    right = jnp.max(jnp.where(masses > 0, high, -jnp.inf))
    valid = valid & jnp.isfinite(right-left) & (right > left)
    # A harmless finite fallback prevents invalid inputs from entering eigh or
    # square-root AD. The returned invalid rule is entirely NaN, never usable.
    low = jnp.where(valid, low, 0.)
    high = jnp.where(valid, high, 1.)
    masses = jnp.where(valid, masses, jnp.ones_like(masses)/masses.size)
    norm = jnp.where(valid, total, 1.)
    left, right = jnp.where(valid, left, 0.), jnp.where(valid, right, 1.)
    legendre, weights = np.polynomial.legendre.leggauss(order)
    u, weights = jnp.asarray((legendre+1)/2), jnp.asarray(weights/2)
    points = low[:, None] + (high-low)[:, None]*u
    probability = (masses[:, None]*weights/norm).reshape(-1)
    displacement = points - left
    if fixed_support:
        # Avoid overflowing recurrence residuals in bins which have
        # identically zero mass throughout the open derivative cell.
        displacement = jnp.where(masses[:, None] > 0, displacement, (right-left)/2)
    x = (2*displacement/(right-left)-1).reshape(-1)

    def step(carry, index):
        previous, current, beta_previous, good = carry
        alpha = jnp.sum(probability*x*current*current)
        residual = (x-alpha)*current-beta_previous*previous
        norm2 = jnp.sum(probability*residual*residual)
        regular = jnp.isfinite(norm2) & (norm2 > 0)
        beta = jnp.sqrt(jnp.where(regular, norm2, 1.))
        good = good & jnp.isfinite(alpha) & (regular | (index == order-1))
        return (current, residual/beta, beta, good), (alpha, beta)

    carry = (jnp.zeros_like(x), jnp.ones_like(x), jnp.asarray(0.), jnp.asarray(True))
    final, (alpha, beta) = jax.lax.scan(step, carry, xs=jnp.arange(order))
    jacobi = jnp.diag(alpha)+jnp.diag(beta[:-1], 1)+jnp.diag(beta[:-1], -1)
    eigenvalues, eigenvectors = jnp.linalg.eigh(jacobi)
    nodes = left+(eigenvalues+1)*(right-left)/2
    result_weights = norm*eigenvectors[0]**2
    valid = valid & final[-1] & jnp.all(jnp.isfinite(nodes) & jnp.isfinite(result_weights))
    return HistogramRule(jnp.where(valid, nodes, jnp.nan),
                         jnp.where(valid, result_weights, jnp.nan),
                         jnp.where(valid, total, jnp.nan), valid)


def histogram_rule(histogram, *, order=16):
    """Gaussian rule for an existing native histogram, preserving its status."""
    result = uniform_bins(histogram.edges[:-1], histogram.edges[1:], histogram.masses, order=order)
    valid = histogram.valid & result.valid
    return HistogramRule(jnp.where(valid, result.nodes, jnp.nan),
                         jnp.where(valid, result.weights, jnp.nan),
                         jnp.where(valid, result.normalization, jnp.nan), valid)


def partitioned_uniform_bins(low, high, masses, boundaries, *, order, valid):
    """Keep one native bin normalization across live response subdivisions."""
    left,right=low[0],high[-1]
    edges=jnp.sort(jnp.concatenate((jnp.atleast_1d(left),jnp.atleast_1d(right),
        jnp.clip(jnp.asarray(boundaries),left,right))))
    width=high-low
    denominator=jnp.where(width>0.,width,1.)

    def piece(interval):
        a,b=interval
        lo=jnp.maximum(low,a)
        hi=jnp.maximum(lo,jnp.minimum(high,b))
        weights=masses*(hi-lo)/denominator
        return jax.lax.cond(jnp.sum(weights)>0.,
            lambda:uniform_bins(lo,hi,weights,order=order,fixed_support=True),
            lambda:HistogramRule(jnp.zeros(order),jnp.zeros(order),jnp.asarray(0.),jnp.asarray(True)))

    pieces=jax.lax.map(piece,(edges[:-1],edges[1:]))
    valid=valid & jnp.all(pieces.valid) & jnp.all(jnp.isfinite(edges))
    return HistogramRule(jnp.where(valid,pieces.nodes.ravel(),jnp.nan),
        jnp.where(valid,pieces.weights.ravel(),jnp.nan),jnp.sum(pieces.normalization),valid)


def local_rule(local, parameters, target, mass, radius, spec, *, order=16, hbarc=.1973269804, boundaries=None):
    """Conditional LocalFGM momentum/removal rule at a specified radius.

    ForcePositiveErmv clips and normalizes at this radius before constructing
    the rule. Removal is evaluated at every live momentum node, retaining the
    native correlation. This function performs no radius or direction average.
    """
    kf = n.local_fermi_momentum(radius, target, hbarc=hbarc)
    histogram = n.local_histogram(local, kf, spec.histogram)
    low, high, probability = histogram.edges[:-1], histogram.edges[1:], histogram.masses
    acceptance = jnp.asarray(1.)
    if spec.force_positive:
        low, high, probability, acceptance = n.positive_removal_histogram(
            histogram, kf, mass, parameters.removal,
            momentum_dependent=spec.momentum_dependent)
    rule = (uniform_bins(low,high,probability,order=order) if boundaries is None else
            partitioned_uniform_bins(low,high,probability,boundaries,order=order,valid=histogram.valid))
    valid = histogram.valid & rule.valid & jnp.isfinite(acceptance) & (acceptance > 0)
    valid = valid & jnp.isfinite(parameters.removal)
    valid = valid & jnp.isfinite(radius) & (radius >= 0) & jnp.isfinite(mass) & (mass > 0)
    valid = valid & jnp.isfinite(hbarc) & (hbarc > 0)
    removal = n.local_removal_energy(rule.nodes, kf, mass, parameters.removal,
                                    momentum_dependent=spec.momentum_dependent)
    return radial.ConditionalRule(jnp.where(valid, rule.nodes, jnp.nan),
                                  jnp.where(valid, removal, jnp.nan),
                                  jnp.where(valid, rule.weights, jnp.nan),
                                  jnp.where(valid, acceptance, jnp.nan), valid)
