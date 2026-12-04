"""Explicit LHAPDF 5.9.1 GRV grid contract, separate from GENIE GRV98LO.

Reference: LHAPDF Collaboration wrapgrv.f (FINT_LHA) and wrapevolve.F.
This is log-bilinear interpolation of the six transformed columns. GENIE's
GRV98LO implementation instead uses ROOT triangles; the two are not aliases.
No upstream PDF tables are distributed. Axes and coefficients remain live.
"""
import hashlib
from pathlib import Path
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np


class Grid(NamedTuple):
    x: jax.Array
    q2: jax.Array
    coefficients: jax.Array
    bounds: jax.Array


def _factors(x):
    # The Fortran exponent is a default-real literal promoted to double.
    exponent = float(np.float32(-.2))
    return jnp.stack([(1-x)**3*x**.5,(1-x)**4*x**.5,
                      (1-x)**7*x**.5,(1-x)**7*x**exponent,
                      (1-x)**7*x**exponent,(1-x)**5*x**exponent],axis=-1)


def read_bytes(payload, *, expected_sha256, member=0):
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable JAX x64 before loading PDFs')
    if not isinstance(payload,bytes):
        raise TypeError('PDF grid must be immutable bytes')
    if hashlib.sha256(payload).hexdigest()!=expected_sha256:
        raise ValueError('PDF asset hash mismatch')
    if member != 0:
        raise ValueError('LHAPDF5 GRV member selection is inactive in the pinned native wrapper; only member zero is qualified')
    lines=payload.decode('ascii').splitlines()
    try:
        start=lines.index("'GRV'")
        count,default=map(int,lines[start+1].split(','))
        if not 0<=count<=2 or not 0<=default<=count:
            raise ValueError('Unsupported GRV member declaration')
        if type(member) is not int or not 0<=member<=count:
            raise ValueError('Unavailable GRV member')
        axes=np.fromstring(' '.join(lines[start+2:start+15]),sep=' ')
        if len(axes)!=95:raise ValueError('Malformed GRV axes')
        x,q2=axes[:68],axes[68:]
        if not np.isfinite(axes).all() or not np.all(np.diff(x)>0) or not np.all(np.diff(q2)>0):
            raise ValueError('Invalid GRV axes')
        if x[0]<=0 or x[-1]!=1 or q2[0]<=0:raise ValueError('Invalid GRV support')
        position=start+15
        blocks=[]
        for _ in range(count+1):
            if not lines[position].startswith('file:'):raise ValueError('Missing GRV member header')
            values=np.fromstring(' '.join(lines[position+1:position+1+67*27]),sep=' ')
            if len(values)!=67*27*6 or not np.isfinite(values).all():raise ValueError('Invalid GRV payload')
            blocks.append(values.reshape(67,27,6));position+=1+67*27
        if lines[position:]!=["'End:'"]:raise ValueError('Trailing GRV content')
        location=lines.index("'MinMax:'")
        bounds=np.fromstring(lines[location+2].replace(',',' '),sep=' ')
        if len(bounds)!=4 or not np.isfinite(bounds).all() or not 0<bounds[0]<bounds[1]<=1 or not 0<bounds[2]<bounds[3]:
            raise ValueError('Invalid GRV public bounds')
    except (IndexError,ValueError) as error:
        raise ValueError(f'Malformed or unsupported GRV grid: {error}') from error
    coefficients=jnp.asarray(blocks[member])/_factors(jnp.asarray(x[:-1]))[:,None,:]
    coefficients=jnp.concatenate([coefficients,jnp.zeros((1,27,6))])
    return Grid(jnp.asarray(x),jnp.asarray(q2),coefficients,jnp.asarray(bounds))


def read(path, *, expected_sha256, member=0):
    return read_bytes(Path(path).read_bytes(),expected_sha256=expected_sha256,member=member)


def evaluate(grid,x,q2):
    """Native GENIE LHAPDF5 AllPDFs convention, flavors ordered -6..6.

    Extrapolation is disabled: public MinMax bounds clamp coordinates, and Q²
    enters through abs(Q²). GRVevolve itself terminates outside its narrower
    hardcoded range; those requests return NaNs rather than a false zero.
    """
    x,q2=jnp.broadcast_arrays(jnp.asarray(x),jnp.asarray(q2))
    finite=jnp.isfinite(x)&jnp.isfinite(q2)
    x=jnp.clip(jnp.where(finite,x,grid.x[0]),grid.bounds[0],grid.bounds[1])
    q2=jnp.clip(jnp.abs(jnp.where(finite,q2,grid.q2[0])),grid.bounds[2],grid.bounds[3])
    valid=finite&(x>=.99e-9)&(x<=1)&(q2>=float(np.float32(.799)))&(q2<=float(np.float32(1.01e6)))
    lx,lq=jnp.log(x),jnp.log(q2)
    ax,aq=jnp.log(grid.x),jnp.log(grid.q2)
    i=jnp.clip(jnp.searchsorted(ax,lx,side='left')-1,0,len(ax)-2)
    j=jnp.clip(jnp.searchsorted(aq,lq,side='left')-1,0,len(aq)-2)
    u=(lx-ax[i])/(ax[i+1]-ax[i]);v=(lq-aq[j])/(aq[j+1]-aq[j])
    a=grid.coefficients
    value=((u*v)[...,None]*a[i+1,j+1]+((1-u)*v)[...,None]*a[i,j+1]
           +(u*(1-v))[...,None]*a[i+1,j]+((1-u)*(1-v))[...,None]*a[i,j])
    value=value*_factors(x)
    uv,dv,de,ud,ss,gl=jnp.moveaxis(value,-1,0)
    us,ds=(ud-de)/2,(ud+de)/2
    zero=jnp.zeros_like(x)
    result=jnp.stack([zero,zero,zero,ss,us,ds,gl,dv+ds,uv+us,ss,zero,zero,zero],axis=-1)
    return jnp.where(valid[...,None],result,jnp.nan)
