"""Live APFEL3.1.1 HEDIS construction grids on an explicit topology.

The native internal grids request (90,3,xmin), (50,5,.1), (40,5,.8)
with default locking. Grid dimensions are static compilation choices; knot
positions remain live. A topology change is rejected, never frozen silently.
Values close to a snapping boundary have no ordinary gradient certificate.
APFEL source/build identity and GPLv3 attribution are in HEDIS_NLO_PRIMITIVES.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

_DEGREES = (3, 5, 5)
_REQUESTED = (90, 50, 40)
_NEXT = (.1, .8)
_EPS = 1e-12


@dataclass(frozen=True)
class Topology:
    intervals: tuple[int, int, int]
    snap_indices: tuple[int, int]
    join_counts: tuple[int, int, int]
    force_last: bool


class Grid(NamedTuple):
    subgrids: tuple
    steps: tuple
    joined: object
    valid: object
    gradient_defined: object


def _host_knots(xmin, n, degree):
    step = -math.log(xmin)/n
    factor = math.exp(step)
    values = [xmin]
    for _ in range(n+degree):
        values.append(values[-1]*factor)
    values[n] = 1.
    return values


def prepare(xmin: float) -> Topology:
    """Select dimensions with native scalar recurrence; no native dependency.

    The caller retains this topology while varying xmin and must inspect the
    result's validity/gradient flags. Re-prepare after a topology transition.
    """
    xmin = float(xmin)
    if not math.isfinite(xmin) or not 0 < xmin < .1:
        raise ValueError('HEDIS grid requires finite 0 < XGrid-Min < 0.1')
    grids, intervals, snaps = [], [], []
    lower = xmin
    for g, (requested, degree) in enumerate(zip(_REQUESTED, _DEGREES)):
        if g:
            prev = grids[-1]
            ix = next(i for i in range(intervals[-1]+1) if _NEXT[g-1] <= prev[i])
            # Native considers the first point at/above the request and its
            # successor, not the point below. Monotonicity makes ix closest.
            assert abs(_NEXT[g-1]-prev[ix]) <= abs(_NEXT[g-1]-prev[ix+1])
            lower = prev[ix]
            remaining = intervals[-1]-ix
            if remaining <= 0:
                raise ValueError('Locked grid has no remaining interval')
            n = math.floor(requested/remaining+.5)*remaining
            snaps.append(ix)
        else:
            n = requested
        if n <= 0 or n+degree > 200:
            raise ValueError('Unsupported APFEL grid dimensions')
        intervals.append(n)
        grids.append(_host_knots(lower, n, degree))
    counts = []
    for g, (values, n) in enumerate(zip(grids, intervals)):
        nextmin = grids[g+1][0] if g < 2 else 1.+_EPS
        count = next((i for i in range(n+1) if nextmin-values[i] < _EPS), n+1)
        counts.append(count)
    joined = [v for grid, count in zip(grids, counts) for v in grid[:count]]
    if not joined or len(joined)-1+_DEGREES[-1] > 200:
        raise ValueError('Joined APFEL grid exceeds native capacity')
    return Topology(tuple(intervals), tuple(snaps), tuple(counts), abs(joined[-1]-1.) > _EPS)


def _knots(xmin, n, degree):
    step = -jnp.log(xmin)/n
    factor = jnp.exp(step)
    def advance(previous, _):
        value = previous*factor
        return value, value
    _, tail = jax.lax.scan(advance, xmin, None, length=n+degree)
    values = jnp.concatenate((xmin[None], tail)).at[n].set(1.)
    return values, step


def construct(xmin, topology: Topology) -> Grid:
    """Construct live knots, rejecting changed snapping/join dimensions.

    The gradient flag excludes snapping boundaries within 128 float64 eps of
    a compared knot. This is a numerical guard, not a smoothing or an altered
    value branch. No downstream NLO observable qualification is implied.
    """
    xmin = jnp.asarray(xmin)
    valid = jnp.isfinite(xmin) & (xmin > 0) & (xmin < .1)
    lower = jnp.where(valid, xmin, 1.07e-6)
    grids, steps = [], []
    smooth = jnp.asarray(True)
    for g, (n, degree) in enumerate(zip(topology.intervals, _DEGREES)):
        if g:
            prev = grids[-1]
            requested = _NEXT[g-1]
            ix = topology.snap_indices[g-1]
            dynamic_ix = jnp.argmax(prev[:topology.intervals[g-1]+1] >= requested)
            valid = valid & (dynamic_ix == ix)
            remaining = topology.intervals[g-1]-dynamic_ix
            count = jnp.floor(_REQUESTED[g]/jnp.maximum(remaining, 1)+.5)*remaining
            valid = valid & (remaining > 0) & (count == n)
            # Both sides of the selected interval matter for local smoothness.
            margin = jnp.minimum(jnp.abs(prev[ix]-requested),
                                 jnp.abs(prev[max(ix-1, 0)]-requested))
            smooth = smooth & (margin > 128*jnp.finfo(jnp.float64).eps*requested)
            lower = prev[ix]
        values, step = _knots(lower, n, degree)
        grids.append(values)
        steps.append(step)
        valid = valid & jnp.all(jnp.diff(values) > 0)
    for g, (values, n, count) in enumerate(zip(grids, topology.intervals, topology.join_counts)):
        nextmin = grids[g+1][0] if g < 2 else 1.+_EPS
        valid = valid & (jnp.sum(nextmin-values[:n+1] >= _EPS) == count)
    joined = jnp.concatenate(tuple(values[:count] for values, count in zip(grids, topology.join_counts)))
    force = jnp.abs(joined[-1]-1.) > _EPS
    valid = valid & (force == topology.force_last)
    if topology.force_last:
        joined = joined.at[-1].set(1.)
    joined = jnp.concatenate((joined, grids[-1][topology.intervals[-1]+1:]))
    masked = tuple(jnp.where(valid, values, jnp.nan) for values in grids)
    return Grid(masked, tuple(steps), jnp.where(valid, joined, jnp.nan), valid, valid & smooth)


def weight(grid, step, degree: int, beta, x):
    """Native internal-grid w_int basis, including its half-open support."""
    x = jnp.asarray(x)
    if degree < 1 or degree >= len(grid)-1:
        raise ValueError('Invalid interpolation degree')
    beta = jnp.asarray(beta, dtype=jnp.int32)
    valid = jnp.isfinite(x) & (beta >= 0) & (beta < len(grid)-degree)
    valid &= jnp.all(jnp.isfinite(grid)) & jnp.all(grid > 0) & jnp.all(jnp.diff(grid) > 0)
    valid &= jnp.isfinite(step) & (step > 0)
    beta = jnp.clip(beta, 0, len(grid)-degree-1)
    lower = jnp.maximum(beta-degree, 0)
    support = (jnp.isfinite(x) & (x >= grid[lower]) & (x < grid[beta+1]))
    safe_x = jnp.where(support, x, grid[beta])
    cell = jnp.searchsorted(grid, safe_x, side='right')-1
    j = beta-cell
    fact = jnp.log(safe_x/grid[beta])/step
    result = jnp.ones_like(safe_x)
    for delta in range(degree+1):
        denom = jnp.where(j != delta, j-delta, 1)
        result = result*jnp.where(j != delta, fact/denom+1, 1.)
    return jnp.where(valid, jnp.where(support, result, 0.), jnp.nan)


def joined_weight(grid, degree: int, beta, x):
    """Native w_int_gen log-Lagrange basis on the joined grid."""
    x = jnp.asarray(x)
    if degree < 1 or degree >= len(grid)-1:
        raise ValueError('Invalid interpolation degree')
    beta = jnp.asarray(beta, dtype=jnp.int32)
    valid = jnp.isfinite(x) & (beta >= 0) & (beta < len(grid)-degree)
    valid &= jnp.all(jnp.isfinite(grid)) & jnp.all(grid > 0) & jnp.all(jnp.diff(grid) > 0)
    beta = jnp.clip(beta, 0, len(grid)-degree-1)
    lower = jnp.maximum(beta-degree, 0)
    support = (jnp.isfinite(x) & (x >= grid[lower]) & (x < grid[beta+1]))
    safe_x = jnp.where(support, x, grid[beta])
    cell = jnp.searchsorted(grid, safe_x, side='right')-1
    result = jnp.ones_like(safe_x)
    for delta in range(degree+1):
        other = cell+delta
        active = other != beta
        denominator = jnp.where(active, jnp.log(grid[beta]/grid[other]), 1.)
        factor = jnp.log(safe_x/grid[other])/denominator
        result = result*jnp.where(active, factor, 1.)
    return jnp.where(valid, jnp.where(support, result, 0.), jnp.nan)
