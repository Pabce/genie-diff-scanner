"""External two-column GENIE spline assets and deuterium suppression.

Reference: GENIE NuclearData and Spline in the pinned implementation.
Data remain caller supplied; table coefficients are not distributed here.
"""
import hashlib
from io import BytesIO
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.numerics import genie_spline


def read_spline_bytes(payload, *, expected_sha256):
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable JAX x64 before loading nuclear data')
    if not isinstance(payload,bytes):
        raise TypeError('Spline table must be immutable bytes')
    if hashlib.sha256(payload).hexdigest()!=expected_sha256:
        raise ValueError('Spline asset hash mismatch')
    data=np.loadtxt(BytesIO(payload),comments='#',dtype=np.float64)
    if data.ndim!=2 or data.shape[1]!=2 or len(data)<5 or not np.isfinite(data).all():
        raise ValueError('Malformed two-column spline asset')
    if not np.all(np.diff(data[:,0])>0):
        raise ValueError('Spline abscissae must be strictly increasing')
    return genie_spline.prepare(data[:,0],data[:,1])


def read_spline(path, *, expected_sha256):
    return read_spline_bytes(Path(path).read_bytes(),expected_sha256=expected_sha256)


def deuterium_suppression(table, q2):
    """Native A=2 QE helper: clamp below 3e-5; return 1 strictly above .20.

    Q² is GeV² and the result is dimensionless. This utility does not provide a
    deuterium cross-section fold. Nonfinite requests retain invalidity.
    """
    q2=jnp.asarray(q2)
    finite=jnp.isfinite(q2)
    coordinate=jnp.maximum(jnp.where(finite,q2,3e-5),3e-5)
    value=jnp.where(q2>.20,1.,genie_spline.evaluate(table,coordinate))
    return jnp.where(finite&table.valid,value,jnp.nan)
