"""Strict reader for GENIE's tabulated lab-frame tensor format.

File layout and interpolation conventions: GENIE TabulatedLabFrameHadronTensor
and BLI2DNonUnifObjectGrid. See docs/QE_C12.md for attribution and limitations.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np


G21_ZERO_TAIL_HASHES = {
    '991b6d79059538e646311188c1a6f00c305b863048272cf3e0fb1389efd59ddc',
    '194edf1f044ae7c5ddcdbe57f2d6541a004604db90343aa972ec0403702f411e',
}


class Tensor(NamedTuple):
    q0: jax.Array
    q3: jax.Array
    values: jax.Array  # q0-major, q3-minor, [W00, ReW0z, Wxx, ImWxy, Wzz]


@dataclass(frozen=True)
class TensorAsset:
    tensor: Tensor
    path: str
    sha256: str
    z: int
    a: int
    kind: str
    compatibility_zero_rows: int = 0


def read_tensor(path, *, expected_sha256=None, policy="strict"):
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable jax_enable_x64 before loading tensors')
    if policy not in ('strict','g21_verified_zero_tail'):raise ValueError('Unknown tensor policy')
    path=Path(path).resolve();payload=path.read_bytes()
    digest=hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest!=expected_sha256:
        raise ValueError('Tensor hash mismatch: '+str(path))
    lines=payload.decode().split('\n',1)
    if len(lines)!=2:raise ValueError('Missing tensor header')
    tokens=iter(lines[1].split());padding=0
    try:
        z,a=int(next(tokens)),int(next(tokens));kind=next(tokens)
        sizes=[int(next(tokens)),int(next(tokens))];axes=[]
        for n in sizes:
            if n<2:raise ValueError('Each tensor axis needs at least two points')
            flag=int(next(tokens))
            if flag==0:
                start,step=float(next(tokens)),float(next(tokens));axis=start+step*np.arange(n)
            elif flag==1:axis=np.array([float(next(tokens)) for _ in range(n)])
            else:raise ValueError('Unknown tensor grid flag')
            if not np.all(np.isfinite(axis)) or not np.all(np.diff(axis)>0):
                raise ValueError('Tensor axes must be finite and strictly increasing')
            axes.append(axis)
        values=np.fromiter((float(x) for x in tokens),dtype=float)
        if (policy=='g21_verified_zero_tail' and digest in G21_ZERO_TAIL_HASHES and
            sizes==[401,401] and values.size==400*401*5 and np.all(values[-5:]==0)):
            padding=401
            values=np.concatenate((values,np.zeros(padding*5)))
        if values.size!=sizes[0]*sizes[1]*5 or not np.all(np.isfinite(values)):
            raise ValueError('Malformed tensor payload')
    except (StopIteration,IndexError) as e:raise ValueError('Truncated tensor header') from e
    return TensorAsset(Tensor(*map(jnp.asarray,axes),jnp.asarray(values.reshape(*sizes,5))),
                       str(path),digest,z,a,kind,padding)


def interpolate(t: Tensor, q0, q3):
    """Native clamped bilinear values; model support is enforced separately.

    At an interior knot choose the lower cell, as std::lower_bound does. Values
    are continuous but coordinate derivatives can be undefined at knots.
    """
    x=jnp.clip(q0,t.q0[0],t.q0[-1]);y=jnp.clip(q3,t.q3[0],t.q3[-1])
    i=jnp.clip(jnp.searchsorted(t.q0,x,side='left')-1,0,t.q0.size-2)
    k=jnp.clip(jnp.searchsorted(t.q3,y,side='left')-1,0,t.q3.size-2)
    u=(x-t.q0[i])/(t.q0[i+1]-t.q0[i]);v=(y-t.q3[k])/(t.q3[k+1]-t.q3[k])
    return (1-u)*((1-v)*t.values[i,k]+v*t.values[i,k+1])+u*((1-v)*t.values[i+1,k]+v*t.values[i+1,k+1])
