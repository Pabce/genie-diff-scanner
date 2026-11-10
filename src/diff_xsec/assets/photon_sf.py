"""Strict external twelve-channel PhotonStrucFunc table loader.

Files remain caller-supplied assets. This loader does not generate, repair,
smooth or fit their contents; hidden PDF/evolution inputs remain separate.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import jax
import numpy as np
from diff_xsec.numerics.genie_spline import prepare

CHANNELS=tuple((hit,probe) for hit in (2212,2112) for probe in (12,-12,14,-14,16,-16))


def load(directory, *, expected_hashes=None):
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable JAX x64 before loading photon structure functions')
    directory=Path(directory);tables={}
    for hit,probe in CHANNELS:
        path=directory/f'PhotonSF_hitnuc{hit}_hitlep{probe}.dat'
        if expected_hashes is None:
            a=np.loadtxt(path,dtype=np.float64)
        else:
            payload=path.read_bytes()
            if sha256(payload).hexdigest()!=expected_hashes[path.name]:
                raise ValueError(f'Photon SF asset hash mismatch: {path.name}')
            a=np.loadtxt(BytesIO(payload),dtype=np.float64,comments=None)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<5 or not np.isfinite(a).all():
            raise ValueError(f'Malformed photon structure-function table: {path}')
        x,y=a.T
        if not np.all(np.diff(x)>0) or x[0]<=0 or x[-1]>1:
            raise ValueError(f'Invalid photon structure-function abscissae: {path}')
        tables[(hit,probe)]=prepare(x,y)
    return tables
