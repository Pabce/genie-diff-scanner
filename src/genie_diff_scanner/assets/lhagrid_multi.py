"""LHAPDF6 logcubic interpolation on contiguous Q subgrids.

The existing single-subgrid arithmetic is reused unchanged. LHAPDF6.5.4
concatenates Q knots, including duplicate threshold knots, and uses upper_bound
to choose an interval. Selecting the higher subgrid at an exact shared boundary
is equivalent, while retaining the one-sided Q slopes on each side. Threshold
ties can be discontinuous and do not have an ordinary derivative certificate.
Only common x/flavor axes and exactly touching Q subgrids are supported here.
"""
from pathlib import Path
from typing import NamedTuple
import hashlib
import jax
import jax.numpy as jnp
import numpy as np
from . import lhagrid


class Grid(NamedTuple):
    blocks: tuple


def load(path, *, expected_sha256, force_positive, interpolator):
    return load_bytes(Path(path).read_bytes(), expected_sha256=expected_sha256,
                      force_positive=force_positive, interpolator=interpolator)


def load_bytes(data, *, expected_sha256, force_positive, interpolator):
    """Load a hash-identified member with explicitly resolved metadata."""
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable jax_enable_x64 before loading PDFs')
    if force_positive not in (0, 1, 2) or interpolator != 'logcubic':
        raise ValueError('Expected resolved ForcePositive 0/1/2 and logcubic')
    if not isinstance(data, bytes):
        raise TypeError('Immutable LHAPDF bytes required')
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError('LHAPDF member hash mismatch')
    sections = data.decode().split('---')
    if len(sections) < 3 or sections[-1].strip():
        raise ValueError('Expected complete lhagrid1 subgrids')
    metadata = dict(line.split(':', 1) for line in sections[0].splitlines() if line.strip())
    if metadata.get('Format', '').strip() != 'lhagrid1':
        raise ValueError('Expected lhagrid1 member format')
    if (metadata.get('Interpolator', interpolator).strip() != interpolator
            or int(metadata.get('ForcePositive', force_positive)) != force_positive):
        raise ValueError('Member conflicts with resolved metadata')
    grids = []
    previous_x = previous_flavors = previous_q = None
    for section in sections[1:-1]:
        lines = [line for line in section.splitlines() if line.strip()]
        if len(lines) < 4:
            raise ValueError('Incomplete LHAPDF subgrid')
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
            raise ValueError('Malformed, nonfinite or unsupported LHAPDF subgrid')
        if grids and (not np.array_equal(x, previous_x)
                      or not np.array_equal(flavors, previous_flavors)
                      or q[0] != previous_q[-1]):
            raise ValueError('Subgrids require common x/flavor axes and exactly shared Q boundaries')
        with np.errstate(over='ignore', under='ignore'):
            q2 = q*q
        if not np.isfinite(q2).all() or not q2[0] > 0 or not np.all(np.diff(q2) > 0):
            raise ValueError('Squared Q knots must be finite, positive and strictly increasing')
        grids.append(lhagrid.Grid(jnp.asarray(x), jnp.asarray(q2), jnp.asarray(flavors),
                                  jnp.asarray(values.reshape(len(x), len(q), len(flavors))),
                                  jnp.asarray(force_positive, dtype=jnp.int32)))
        previous_x, previous_flavors, previous_q = x, flavors, q
    return Grid(tuple(grids))


def prepare(grid):
    """Keep every subgrid's axes and values live in coefficient preparation."""
    if not grid.blocks:
        raise ValueError('At least one LHAPDF subgrid is required')
    return Grid(tuple(lhagrid.prepare(block) for block in grid.blocks))


def evaluate(grid, x, q2):
    """Return all flavors in-grid; ties select the higher Q subgrid."""
    if not grid.blocks:
        raise ValueError('At least one LHAPDF subgrid is required')
    x, q2 = jnp.broadcast_arrays(jnp.asarray(x), jnp.asarray(q2))
    first, last = grid.blocks[0], grid.blocks[-1]
    valid = (jnp.isfinite(x) & jnp.isfinite(q2) & (x >= first.x[0])
             & (x <= first.x[-1]) & (q2 >= first.q2[0]) & (q2 <= last.q2[-1]))
    safe_q = jnp.where(jnp.isfinite(q2), q2, first.q2[0])
    safe_x = jnp.where(jnp.isfinite(x), x, first.x[0])
    safe_x = jnp.where(safe_x < first.x[0], first.x[0],
                       jnp.where(safe_x > first.x[-1], first.x[-1], safe_x))
    value = jnp.zeros(x.shape+(len(first.flavors),), dtype=jnp.float64)
    for block in grid.blocks:
        local_q = jnp.where(safe_q < block.q2[0], block.q2[0],
                            jnp.where(safe_q > block.q2[-1], block.q2[-1], safe_q))
        candidate = lhagrid.evaluate(block, safe_x, local_q)
        value = jnp.where((safe_q >= block.q2[0])[..., None], candidate, value)
    return jnp.where(valid[..., None], value, jnp.nan)


def xfx_q2(grid, flavor, x, q2):
    """PID0 aliases gluon21; an absent flavor is zero only inside the domain."""
    values = evaluate(grid, x, q2)
    pid = jnp.where(jnp.asarray(flavor) == 0, 21, flavor)
    match = grid.blocks[0].flavors == pid[..., None]
    value = jnp.sum(jnp.where(match, values, 0.), axis=-1)
    return jnp.where(jnp.all(jnp.isfinite(values), axis=-1), value, jnp.nan)
