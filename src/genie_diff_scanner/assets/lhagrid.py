"""External single-subgrid LHAPDF6 assets with log-Hermite interpolation.

This bounded reader implements the mathematical interpolation contract of
LHAPDF 6.5.4 (GridPDF and LogBicubicInterpolator). It does not implement PDF
evolution, extrapolation, or multiple Q subgrids. Those inputs fail explicitly.
External tables are not redistributed. Coefficient preparation is pure JAX:
table values and axes remain connected when preparation occurs within AD.
"""
from pathlib import Path
from typing import NamedTuple
import hashlib
import jax
import jax.numpy as jnp
import numpy as np


class Grid(NamedTuple):
    x: jax.Array
    q2: jax.Array
    flavors: jax.Array
    values: jax.Array  # x, Q2, flavor; contains x*f
    force_positive: jax.Array


class PreparedGrid(NamedTuple):
    x: jax.Array
    q2: jax.Array
    flavors: jax.Array
    values: jax.Array
    coefficients: jax.Array  # x interval, Q2 knot, flavor, descending powers
    force_positive: jax.Array


def load(path, *, expected_sha256, force_positive, interpolator):
    return load_bytes(Path(path).read_bytes(), expected_sha256=expected_sha256,
                      force_positive=force_positive, interpolator=interpolator)


def load_bytes(data, *, expected_sha256, force_positive, interpolator):
    """Read one hash-identified lhagrid1 member; positivity is resolved metadata.

    Passing resolved metadata explicitly avoids silently inheriting the
    machine's global lhapdf.conf. The caller records member/set/global provenance.
    """
    if not jax.config.x64_enabled:
        raise RuntimeError("Enable jax_enable_x64 before loading PDFs")
    if force_positive not in (0, 1, 2):
        raise ValueError("ForcePositive must be 0, 1 or 2")
    if interpolator != 'logcubic':
        raise ValueError("Only the resolved logcubic interpolator is supported")
    if not isinstance(data, bytes):
        raise TypeError('Immutable LHAPDF bytes required')
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("LHAPDF member hash mismatch")
    blocks = data.decode().split("---")
    if len(blocks) != 3 or blocks[-1].strip():
        raise ValueError("Only a complete single-subgrid lhagrid1 member is supported")
    metadata = dict(line.split(":", 1) for line in blocks[0].splitlines() if line.strip())
    if metadata.get("Format", "").strip() != "lhagrid1":
        raise ValueError("Expected lhagrid1 member format")
    if metadata.get('Interpolator', interpolator).strip() != interpolator:
        raise ValueError("Member Interpolator conflicts with resolved metadata")
    if int(metadata.get('ForcePositive', force_positive)) != force_positive:
        raise ValueError("Member ForcePositive conflicts with resolved metadata")
    lines = [line for line in blocks[1].splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError("Incomplete LHAPDF member")
    # float() and int() reject malformed tokens rather than np.fromstring's
    # permissive partial parsing.
    x = np.array([float(s) for s in lines[0].split()])
    q = np.array([float(s) for s in lines[1].split()])
    flavors = np.array([int(s) for s in lines[2].split()], dtype=np.int32)
    values = np.array([[float(s) for s in line.split()] for line in lines[3:]])
    if (len(x) < 4 or len(q) < 2 or not len(flavors)
            or values.shape != (len(x)*len(q), len(flavors))
            or not np.isfinite(values).all() or not np.isfinite(x).all()
            or not np.isfinite(q).all() or not np.all(np.diff(x) > 0)
            or not np.all(np.diff(q) > 0) or not 0 < x[0] < x[-1] <= 1
            or not q[0] > 0 or len(set(flavors)) != len(flavors)):
        raise ValueError("Malformed, nonfinite or unsupported LHAPDF grid")
    with np.errstate(over='ignore', under='ignore'):
        q2 = q*q
    if not np.isfinite(q2).all() or not q2[0] > 0 or not np.all(np.diff(q2) > 0):
        raise ValueError("Squared Q knots must be finite, positive and strictly increasing")
    return Grid(jnp.asarray(x), jnp.asarray(q2), jnp.asarray(flavors),
                jnp.asarray(values.reshape(len(x), len(q), len(flavors))),
                jnp.asarray(force_positive, dtype=jnp.int32))


def prepare(grid):
    """Construct cubic Hermite coefficients from averaged adjacent secants."""
    dx = jnp.diff(jnp.log(grid.x))[:, None, None]
    secants = jnp.diff(grid.values, axis=0) / dx
    slopes = jnp.concatenate((secants[:1], (secants[:-1]+secants[1:])/2,
                              secants[-1:]), axis=0)
    lo, hi = grid.values[:-1], grid.values[1:]
    dl, dh = slopes[:-1]*dx, slopes[1:]*dx
    coeff = jnp.stack((dh+dl-2*hi+2*lo, 3*hi-3*lo-2*dl-dh, dl, lo), axis=-1)
    return PreparedGrid(grid.x, grid.q2, grid.flavors, grid.values, coeff,
                        grid.force_positive)


def evaluate(grid, x, q2):
    """Return x*f for all stored flavors, with strict in-grid support.

    Outside this reader's declared domain returns NaN, not an extrapolated
    value or physical zero. Positivity forcing can introduce derivative kinks.
    """
    x, q2 = jnp.broadcast_arrays(jnp.asarray(x), jnp.asarray(q2))
    valid = (jnp.isfinite(x) & jnp.isfinite(q2) & (x >= grid.x[0])
             & (x <= grid.x[-1]) & (q2 >= grid.q2[0]) & (q2 <= grid.q2[-1]))
    # Keep invalid branches finite internally; validity is restored at return.
    sx = jnp.where(jnp.isfinite(x), x, grid.x[0])
    sq = jnp.where(jnp.isfinite(q2), q2, grid.q2[0])
    sx = jnp.where(sx < grid.x[0], grid.x[0], jnp.where(sx > grid.x[-1], grid.x[-1], sx))
    sq = jnp.where(sq < grid.q2[0], grid.q2[0], jnp.where(sq > grid.q2[-1], grid.q2[-1], sq))
    ix = jnp.clip(jnp.searchsorted(grid.x, sx, side="right")-1, 0, len(grid.x)-2)
    iq = jnp.clip(jnp.searchsorted(grid.q2, sq, side="right")-1, 0, len(grid.q2)-2)
    lx, lq = jnp.log(grid.x), jnp.log(grid.q2)
    tx = (jnp.log(sx)-lx[ix])/(lx[ix+1]-lx[ix])
    dq = lq[iq+1]-lq[iq]
    tq = (jnp.log(sq)-lq[iq])/dq
    if len(grid.q2) == 2:
        low = grid.values[ix, iq] + tx[..., None]*(grid.values[ix+1, iq]-grid.values[ix, iq])
        high = grid.values[ix, iq+1] + tx[..., None]*(grid.values[ix+1, iq+1]-grid.values[ix, iq+1])
        value = low + tq[..., None]*(high-low)
    else:
        def along_x(j):
            c = grid.coefficients[ix, j]
            t = tx[..., None]
            return c[..., 0]*t**3+c[..., 1]*t**2+c[..., 2]*t+c[..., 3]
        low, high = along_x(iq), along_x(iq+1)
        previous = jnp.maximum(iq-1, 0)
        following = jnp.minimum(iq+2, len(grid.q2)-1)
        # One-sided derivatives at outer knots, average neighboring secants
        # at interior knots; scale them by the selected interval width.
        left_width = jnp.where(iq > 0, lq[iq]-lq[previous], 1.)
        right_width = jnp.where(iq < len(grid.q2)-2, lq[following]-lq[iq+1], 1.)
        delta = high-low
        dl = jnp.where((iq == 0)[..., None], delta,
                       (delta+(low-along_x(previous))*(dq/left_width)[..., None])/2)
        dh = jnp.where((iq == len(grid.q2)-2)[..., None], delta,
                       (delta+(along_x(following)-high)*(dq/right_width)[..., None])/2)
        t = tq[..., None]
        value = (2*t**3-3*t**2+1)*low+(t**3-2*t**2+t)*dl+(-2*t**3+3*t**2)*high+(t**3-t**2)*dh
    value = jnp.where(grid.force_positive == 1, jnp.maximum(value, 0.), value)
    value = jnp.where(grid.force_positive == 2, jnp.maximum(value, 1e-10), value)
    return jnp.where(valid[..., None], value, jnp.nan)


def xfx_q2(grid, flavor, x, q2):
    """Select one flavor; PID 0 aliases gluon 21; absent flavors are zero."""
    values = evaluate(grid, x, q2)
    pid = jnp.where(jnp.asarray(flavor) == 0, 21, flavor)
    match = grid.flavors == pid[..., None]
    value = jnp.sum(jnp.where(match, values, 0.), axis=-1)
    # Retain strict-domain failure even for an absent flavor.
    return jnp.where(jnp.all(jnp.isfinite(values), axis=-1), value, jnp.nan)
