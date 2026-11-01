"""Pure LHAPDF6.5.4 AlphaS_Ipol interpolation and its extrapolation rules.

The input is resolved metadata, not a native-library callback. Every table value
and knot stays live in the numerical kernel. Shared subgrid thresholds select
the upper branch and can be nondifferentiable; the raw returned derivative is
not a certificate at those ties or at the native abs(alpha_s)=2 sentinel.
"""
from pathlib import Path
from typing import NamedTuple
import ast
import hashlib
import jax
import jax.numpy as jnp
import numpy as np


class Block(NamedTuple):
    q2: jax.Array
    values: jax.Array


class Table(NamedTuple):
    blocks: tuple


def load(metadata_files):
    """Resolve hash-locked global, set and member metadata in that order.

    Each element is (path, expected_sha256); only the ipol alpha_s model and
    exactly touching, at-least-three-knot blocks are supported by this reader.
    """
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable jax_enable_x64 before loading alpha_s')
    resolved = {}
    for path, expected_hash in metadata_files:
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError('AlphaS metadata hash mismatch')
        for line in data.decode().split('---')[0].splitlines():
            if ':' in line and not line.lstrip().startswith('#'):
                key, value = line.split(':', 1)
                resolved[key.strip()] = value.strip()
    if resolved.get('AlphaS_Type') != 'ipol':
        raise ValueError('Only resolved AlphaS_Type=ipol is supported')
    q = np.asarray(ast.literal_eval(resolved['AlphaS_Qs']), dtype=float)
    values = np.asarray(ast.literal_eval(resolved['AlphaS_Vals']), dtype=float)
    if (q.ndim != 1 or values.shape != q.shape or len(q) < 3
            or not np.isfinite(q).all() or not np.isfinite(values).all()
            or not np.all(q > 0) or not np.all(values > 0) or not np.all(np.diff(q) >= 0)):
        raise ValueError('Malformed or unsupported AlphaS interpolation data')
    with np.errstate(over='ignore', under='ignore'):
        q2 = q*q
    if not np.isfinite(q2).all() or not np.all(q2 > 0):
        raise ValueError('Squared AlphaS Q knots must be finite and positive')
    delta = np.diff(q2)
    split = np.flatnonzero(abs(delta) < np.finfo(float).eps)+1
    if np.any(delta[split-1] != 0):
        raise ValueError('Only exactly shared AlphaS threshold knots are supported')
    indices = [0, *map(int, split), len(q2)]
    blocks = []
    for lo, hi in zip(indices[:-1], indices[1:]):
        if hi-lo < 3 or not np.all(np.diff(q2[lo:hi]) > 0):
            raise ValueError('AlphaS_Ipol requires at least three distinct knots per subgrid')
        blocks.append(Block(jnp.asarray(q2[lo:hi]), jnp.asarray(values[lo:hi])))
    return Table(tuple(blocks))


def evaluate(table, q2):
    """Evaluate alpha_s(Q²), including native low-power/high-constant tails."""
    if not table.blocks:
        raise ValueError('An AlphaS table requires at least one subgrid')
    q2 = jnp.asarray(q2)
    first, last = table.blocks[0], table.blocks[-1]
    valid = jnp.isfinite(q2) & (q2 > 0)
    safe_q = jnp.where(valid, q2, first.q2[0])
    value = jnp.zeros_like(safe_q, dtype=jnp.float64)
    for block in table.blocks:
        local_q = jnp.where(safe_q < block.q2[0], block.q2[0],
                            jnp.where(safe_q > block.q2[-1], block.q2[-1], safe_q))
        lq = jnp.log(block.q2)
        secants = jnp.diff(block.values)/jnp.diff(lq)
        slopes = jnp.concatenate((secants[:1], (secants[:-1]+secants[1:])/2, secants[-1:]))
        i = jnp.clip(jnp.searchsorted(block.q2, local_q, side='right')-1, 0, len(block.q2)-2)
        width = lq[i+1]-lq[i]
        t = (jnp.log(local_q)-lq[i])/width
        result = ((2*t**3-3*t**2+1)*block.values[i]+(t**3-2*t**2+t)*slopes[i]*width
                  +(-2*t**3+3*t**2)*block.values[i+1]+(t**3-t**2)*slopes[i+1]*width)
        result = jnp.where(abs(result) < 2., result, jnp.finfo(jnp.float64).max)
        value = jnp.where(safe_q >= block.q2[0], result, value)
    power = jnp.log10(first.values[1]/first.values[0])/jnp.log10(first.q2[1]/first.q2[0])
    # Avoid needless overflow in the inactive low-Q expression.
    low_q = jnp.where(safe_q < first.q2[0], safe_q, first.q2[0])
    low = first.values[0]*(low_q/first.q2[0])**power
    value = jnp.where(safe_q < first.q2[0], low, value)
    value = jnp.where(safe_q > last.q2[-1], last.values[-1], value)
    return jnp.where(valid, value, jnp.nan)
