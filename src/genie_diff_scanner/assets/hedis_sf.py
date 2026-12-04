"""Read exact external HEDIS SF snapshots with explicit construction axes.

This loader does not construct SF tables or qualify derivatives through their
XML-dependent production. Use a construction-aware manifest and a live builder
for varied constructor inputs. Interpolation is the existing native BLI2D law.
"""
import hashlib
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.hedis_lo import Tables, evaluate_tables


def read_bytes(payload, *, expected_sha256, x, q2):
    if not jax.config.x64_enabled:raise RuntimeError('HEDIS assets require JAX x64')
    if not isinstance(payload,bytes):raise TypeError('Immutable HEDIS bytes required')
    if hashlib.sha256(payload).hexdigest()!=expected_sha256:raise ValueError('HEDIS asset hash mismatch')
    x,q2=np.asarray(x,dtype=np.float64),np.asarray(q2,dtype=np.float64)
    if (x.ndim!=1 or q2.ndim!=1 or len(x)<2 or len(q2)<2 or
        not np.isfinite(x).all() or not np.isfinite(q2).all() or
        not np.all(np.diff(x)>0) or not np.all(np.diff(q2)>0) or
        x[0]<=0 or x[-1]>1 or q2[0]<=0):
        raise ValueError('Invalid explicit HEDIS construction axes')
    values=np.array([float(s) for s in payload.split()],dtype=np.float64)
    if values.size!=3*len(x)*len(q2) or not np.isfinite(values).all():
        raise ValueError('Incomplete or nonfinite HEDIS structure-function table')
    values=values.reshape(3,len(q2),len(x)).transpose(1,2,0)[None,...]
    return Tables(jnp.asarray(x),jnp.asarray(q2),jnp.asarray(values),jnp.asarray(True))


def read(path, *, expected_sha256, x, q2):
    return read_bytes(Path(path).read_bytes(),expected_sha256=expected_sha256,x=x,q2=q2)
