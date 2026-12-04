"""Strict external twelve-channel PhotonStrucFunc table loader.

Files remain caller-supplied assets. This loader does not generate, repair,
smooth or fit their contents; hidden PDF/evolution inputs remain separate.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import jax
import numpy as np
from genie_diff_scanner.numerics.genie_spline import prepare

CHANNELS=tuple((hit,probe) for hit in (2212,2112) for probe in (12,-12,14,-14,16,-16))


def load(directory, *, expected_hashes=None):
    directory=Path(directory)
    payloads={f'PhotonSF_hitnuc{hit}_hitlep{probe}.dat':
              (directory/f'PhotonSF_hitnuc{hit}_hitlep{probe}.dat').read_bytes()
              for hit,probe in CHANNELS}
    return load_bytes(payloads,expected_hashes=expected_hashes)


def load_bytes(payloads, *, expected_hashes=None):
    """Consume one immutable snapshot of all twelve required channels."""
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable JAX x64 before loading photon structure functions')
    names={f'PhotonSF_hitnuc{hit}_hitlep{probe}.dat' for hit,probe in CHANNELS}
    if set(payloads)!=names:raise ValueError('Exactly twelve photon SF payloads required')
    tables={}
    for hit,probe in CHANNELS:
        name=f'PhotonSF_hitnuc{hit}_hitlep{probe}.dat'
        payload=payloads[name]
        if not isinstance(payload,bytes):raise TypeError('Immutable photon SF bytes required')
        if expected_hashes is None:
            a=np.loadtxt(BytesIO(payload),dtype=np.float64)
        else:
            if sha256(payload).hexdigest()!=expected_hashes[name]:
                raise ValueError(f'Photon SF asset hash mismatch: {name}')
            a=np.loadtxt(BytesIO(payload),dtype=np.float64,comments=None)
        if a.ndim!=2 or a.shape[1]!=2 or len(a)<5 or not np.isfinite(a).all():
            raise ValueError(f'Malformed photon structure-function table: {name}')
        x,y=a.T
        if not np.all(np.diff(x)>0) or x[0]<=0 or x[-1]>1:
            raise ValueError(f'Invalid photon structure-function abscissae: {name}')
        tables[(hit,probe)]=prepare(x,y)
    return tables
