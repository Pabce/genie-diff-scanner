"""Strict external GRV98 LO asset reader and pinned ROOT log-triangular interpolation.

The file contains x*f(x). It is not redistributed. Interpolation acts on the
six native preconditioned columns, before reconstructing the sea flavours.
"""
from pathlib import Path
from typing import NamedTuple
import hashlib
import json
import jax
import jax.numpy as jnp
import numpy as np


class Grid(NamedTuple):
    x: jax.Array
    q2: jax.Array
    diagonals: jax.Array
    coefficients: jax.Array  # x, Q2, six native transformed columns


class PreparedGrid(NamedTuple):
    x: jax.Array
    q2: jax.Array
    diagonals: jax.Array
    planes: jax.Array  # x cell, Q2 cell, triangle, [constant,u,v], flavour


def prepare(grid):
    """Re-express each native triangle as an affine polynomial, exactly.

    The source grid is a fixed external asset in XML fits. Keeping this as
    pure JAX algebra also permits derivatives of vertex values when called
    within a larger differentiated computation. No new sampling is involved.
    """
    a=grid.coefficients;ll=a[:-1,:-1];lr=a[1:,:-1];ul=a[:-1,1:];ur=a[1:,1:]
    rising=jnp.stack([jnp.stack([ll,lr-ll,ur-lr],axis=2),
                      jnp.stack([ll,ur-ul,ul-ll],axis=2)],axis=2)
    falling=jnp.stack([jnp.stack([ll,lr-ll,ul-ll],axis=2),
                       jnp.stack([lr+ul-ur,ur-ul,ur-lr],axis=2)],axis=2)
    planes=jnp.where(grid.diagonals[:,:,None,None,None],rising,falling)
    return PreparedGrid(grid.x,grid.q2,grid.diagonals,planes)


REFERENCE_SHA256="8320112ee7446816d5352c30febdf538fffcc979f5ddbbf709ebd531909c9967"
TOPOLOGY_SHA256="ed3b14194d15a906b28967e0c7e1bef542829a13871b5ea75857ddbfe0d8b196"


def load(path):
    return load_bytes(Path(path).read_bytes())


def load_bytes(payload):
    """Parse the same immutable bytes whose external identity was checked."""
    if not jax.config.x64_enabled:
        raise RuntimeError('Enable jax_enable_x64 before loading PDFs')
    if not isinstance(payload, bytes):
        raise TypeError('Immutable GRV98 bytes required')
    if hashlib.sha256(payload).hexdigest()!=REFERENCE_SHA256:
        raise ValueError("GRV98 asset hash mismatch")
    text=payload.decode('ascii').splitlines()
    if len(text)<36 or text[34]!="file: grv98lo_pdflib.grid (don't remove this line)":
        raise ValueError('Not the supported GRV98 LO grid format')
    axes=np.fromstring(' '.join(text[21:34]),sep=' ')
    data=np.fromstring(' '.join(text[35:35+67*27]),sep=' ')
    if axes.size!=95 or data.size!=67*27*6 or not np.all(np.isfinite(data)):
        raise ValueError('Incomplete/nonfinite GRV98 grid')
    if text[35+67*27:] != ["'End:'"]:
        raise ValueError("Unexpected trailing GRV98 content")
    x=axes[:68];q2=axes[68:]
    if not(np.all(np.diff(x)>0) and np.all(np.diff(q2)>0) and x[0]>0 and x[-1]==1 and q2[0]==.8):
        raise ValueError('Unsupported GRV98 axes')
    a=x[:-1];b=1-a
    factors=np.stack([b**3*a**.5,b**4*a**.5,b**7*a**.5,b**7*a**(-.2),b**7*a**(-.2),b**5*a**(-.2)],axis=-1)
    coefficients=np.concatenate([data.reshape(67,27,6)/factors[:,None,:],np.zeros((1,27,6))])
    topology_bytes=Path(__file__).with_name("grv98_root640_topology.json").read_bytes()
    if hashlib.sha256(topology_bytes).hexdigest()!=TOPOLOGY_SHA256:
        raise ValueError('Pinned ROOT 6.40 GRV98 topology identity mismatch')
    topology=json.loads(topology_bytes)
    return Grid(jnp.asarray(x),jnp.asarray(q2),jnp.asarray(topology["diagonals"]),jnp.asarray(coefficients))


def evaluate(grid,x,q2):
    x=jnp.clip(x,grid.x[0],grid.x[-1])
    q2=jnp.minimum(jnp.where(q2<=.8,.80001,q2),grid.q2[-1])
    lx=jnp.log(x);lq=jnp.log(q2);gx=jnp.log(grid.x);gq=jnp.log(grid.q2)
    i=jnp.clip(jnp.searchsorted(gx,lx,side='right')-1,0,len(gx)-2)
    j=jnp.clip(jnp.searchsorted(gq,lq,side='right')-1,0,len(gq)-2)
    u=(lx-gx[i])/(gx[i+1]-gx[i]);v=(lq-gq[j])/(gq[j+1]-gq[j])
    if isinstance(grid,PreparedGrid):
        first=jnp.where(grid.diagonals[i,j],u>=v,u+v<=1)
        plane=grid.planes[i,j,jnp.where(first,0,1)]
        t=plane[0]+u*plane[1]+v*plane[2]
    else:
        a=grid.coefficients
        ll=a[i,j];lr=a[i+1,j];ul=a[i,j+1];ur=a[i+1,j+1]
        rising=jnp.where(u>=v,(1-u)*ll+(u-v)*lr+v*ur,(1-v)*ll+(v-u)*ul+u*ur)
        falling=jnp.where(u+v<=1,(1-u-v)*ll+u*lr+v*ul,(1-v)*lr+(1-u)*ul+(u+v-1)*ur)
        t=jnp.where(grid.diagonals[i,j],rising,falling)
    b=1-x
    t=t*jnp.stack([b**3*x**.5,b**4*x**.5,b**7*x**.5,b**7*x**(-.2),b**7*x**(-.2),b**5*x**(-.2)])
    return jnp.stack([t[0],t[1],(t[3]-t[2])/2,(t[3]+t[2])/2,t[4],t[5]])


def effective_q2(grid,q2):
    return jnp.minimum(jnp.where(q2<=.8,.80001,q2),grid.q2[-1])


Q2_FLOOR_BRANCH=.8


@jax.custom_jvp
def floor_on_smooth_branch(q2_floor):
    """A lower limit of the Q2 the PDFs are read at (PDF-Q2min), for differentiation.

    ``evaluate`` reads every Q2 <= 0.8 GeV^2 at 0.80001, as GENIE does: below and at 0.8 the PDFs do not
    depend on the limit, above it they do, and the value steps at 0.8 (0.80001 gives the prediction of 0.8).
    The value passes through unchanged. The derivative is that of the branch above 0.8; at or below 0.8 a
    derivative with respect to the limit is NaN, not the zero of the constant branch, because no two-sided
    derivative exists there. Derivatives with respect to anything else are untouched.

    ``evaluate`` selects the constant 0.80001 with ``where``, which drops the tangent of the limit and with it
    this NaN: multiply the result by ``one_on_smooth_branch`` of the same limit to carry it to the output."""
    return q2_floor


@floor_on_smooth_branch.defjvp
def _floor_on_smooth_branch_jvp(primals,tangents):
    (q2_floor,),(rate,)=primals,tangents
    return q2_floor,jnp.where(q2_floor>Q2_FLOOR_BRANCH,rate,jnp.where(rate!=0,jnp.nan,0.))


@jax.custom_jvp
def one_on_smooth_branch(q2_floor):
    """One, with no derivative above 0.8 GeV^2 and a NaN derivative with respect to the limit at or below it
    (see ``floor_on_smooth_branch``): a factor that marks every result built with that limit."""
    return jnp.ones_like(q2_floor)


@one_on_smooth_branch.defjvp
def _one_on_smooth_branch_jvp(primals,tangents):
    (q2_floor,),(rate,)=primals,tangents
    return jnp.ones_like(q2_floor),jnp.where((q2_floor<=Q2_FLOOR_BRANCH)&(rate!=0),jnp.nan,0.)*jnp.ones_like(q2_floor)


def diagonal_crossings(grid,q2):
    """x positions of triangle edges at this Q2; differentiable within a row."""
    q=effective_q2(grid,q2);gq=jnp.log(grid.q2)
    j=jnp.clip(jnp.searchsorted(grid.q2,q,side='right')-1,0,len(gq)-2)
    v=(jnp.log(q)-gq[j])/(gq[j+1]-gq[j])
    frac=jnp.where(grid.diagonals[:,j],v,1-v)
    return jnp.exp(jnp.log(grid.x[:-1])+frac*jnp.diff(jnp.log(grid.x)))
