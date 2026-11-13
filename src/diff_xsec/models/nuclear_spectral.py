"""Native 2D Benhar SpectralFunc with strict external assets, pure JAX.

The external table and ROOT 6.40.00 connectivity jointly define this model.
Only numerical connectivity is exported; coefficient data remain user supplied.
GENIE b230cbdd, SpectralFunc.cxx, is the implementation source (GENIE
Collaboration/Costas Andreopoulos). No inclusive cross-section fold is implied.
"""
from pathlib import Path
from io import BytesIO
from typing import NamedTuple
import hashlib
import json
import jax
import jax.numpy as jnp
import numpy as np

ASSET_SHA={12:'951d532b7b2430a1eb5d8d7c3a5d434b703956afa828bb0b462dd5e17dacac3e',56:'82c8899e3abd8a0dcf9504b7cfaee55c9c3b4a3e542bbddf38d9d87a0d21a95a'}
TOPOLOGY_SHA={12:'3e4e474af8a307e454702caf390ffdabc50686d23c6d1273308d5e626a64929c',56:'f436d9ef4e3e77e495471f0e75b002b50060cdbcbcf8f70a26a9fc82437a829a'}

class Grid(NamedTuple):
    momentum: object
    removal: object
    density: object
    diagonals: object

class JointRule(NamedTuple):
    momentum: object
    removal: object
    weights: object
    normalization: object
    valid: object


def load(path,topology_path,target):
    return load_bytes(Path(path).read_bytes(),Path(topology_path).read_bytes(),target)


def load_bytes(payload,topology_payload,target):
    """Load the externally supplied pinned table and native connectivity export."""
    if not jax.config.x64_enabled:raise RuntimeError('Spectral assets require JAX x64')
    if (target.a,target.z) not in ((12,6),(56,26)):
        raise NotImplementedError('Native 2D spectral assets exist only for exact C12/Fe56 targets')
    if not isinstance(payload,bytes) or not isinstance(topology_payload,bytes):raise TypeError('Immutable spectral bytes required')
    if hashlib.sha256(payload).hexdigest()!=ASSET_SHA[target.a]:raise ValueError('Spectral-function asset hash mismatch')
    if hashlib.sha256(topology_payload).hexdigest()!=TOPOLOGY_SHA.get(target.a):raise ValueError('Native connectivity hash mismatch')
    topology=json.loads(topology_payload);data=np.loadtxt(BytesIO(payload))
    if data.shape!=(3200,3) or not np.all(np.isfinite(data)):raise ValueError('Invalid spectral asset data')
    values=data.reshape(40,80,3);p=values[:,0,0]*.001;w=values[0,:,1]*.001
    if not np.all(values[:,:,0]==values[:,0,0,None]) or not np.all(values[:,:,1]==values[0,:,1][None,:]):raise ValueError('Unexpected native grid ordering')
    if not np.all(np.diff(p)>0) or not np.all(np.diff(w)>0):raise ValueError('Invalid spectral axes')
    diagonal=np.asarray(topology['diagonals'])
    if topology['a']!=target.a or topology['root_version']!='6.40.00' or topology['triangles']!=6162 or diagonal.shape!=(39,79) or not np.all((diagonal==0)|(diagonal==1)):raise ValueError('Unsupported native connectivity')
    density=values[:,:,2]*p[:,None]**2
    if np.any(density<0) or not np.any(density>0):raise ValueError('Invalid spectral density')
    return Grid(jnp.asarray(p),jnp.asarray(w),jnp.asarray(density),jnp.asarray(diagonal,dtype=bool))


def probability(grid,momentum,removal):
    """Raw native Prob(p,w), including zero outside the rectangular convex hull.

    Table probability is multiplied by momentum in GeV squared before native
    interpolation. This is neither a normalized PDF nor a product of marginals.
    """
    p,w=jnp.broadcast_arrays(jnp.asarray(momentum),jnp.asarray(removal))
    i=jnp.clip(jnp.searchsorted(grid.momentum,p,side='right')-1,0,len(grid.momentum)-2)
    j=jnp.clip(jnp.searchsorted(grid.removal,w,side='right')-1,0,len(grid.removal)-2)
    u=(p-grid.momentum[i])/(grid.momentum[i+1]-grid.momentum[i]);v=(w-grid.removal[j])/(grid.removal[j+1]-grid.removal[j])
    a=grid.density;ll=a[i,j];lr=a[i+1,j];ul=a[i,j+1];ur=a[i+1,j+1]
    rising=jnp.where(u>=v,(1-u)*ll+(u-v)*lr+v*ur,(1-v)*ll+(v-u)*ul+u*ur)
    falling=jnp.where(u+v<=1,(1-u-v)*ll+u*lr+v*ul,(1-v)*lr+(1-u)*ul+(u+v-1)*ur)
    result=jnp.where(grid.diagonals[i,j],rising,falling)
    inside=(p>=grid.momentum[0])&(p<=grid.momentum[-1])&(w>=grid.removal[0])&(w<=grid.removal[-1])
    return jnp.where(jnp.isfinite(p)&jnp.isfinite(w),jnp.where(inside,result,0.),jnp.nan)


def _triangles(grid):
    p,w=jnp.meshgrid(grid.momentum,grid.removal,indexing='ij')
    points=jnp.stack((p,w,grid.density),axis=-1)
    ll=points[:-1,:-1];lr=points[1:,:-1];ul=points[:-1,1:];ur=points[1:,1:]
    rising=jnp.stack((jnp.stack((ll,lr,ur),axis=-2),jnp.stack((ll,ur,ul),axis=-2)),axis=-3)
    falling=jnp.stack((jnp.stack((ll,lr,ul),axis=-2),jnp.stack((lr,ur,ul),axis=-2)),axis=-3)
    return jnp.where(grid.diagonals[:,:,None,None,None],rising,falling).reshape(-1,3,3)


def joint_rule(grid,rule):
    """Normalized joint p/removal nodes from positive Duffy triangle rules.

    The native rejection ceiling is 1.1 times the maximum table vertex. Linear
    interpolation is convex inside each triangle, so that ceiling is valid.
    Consequently this normalized measure is also the native generated-state
    measure conditional on successful sampling, without sampler saturation.
    """
    triangles=_triangles(grid);u=rule.nodes[:,None];v=rule.nodes[None,:]
    barycentric=jnp.stack(jnp.broadcast_arrays(1-u-(1-u)*v,u,(1-u)*v),axis=-1)
    points=jnp.einsum('uvk,tka->tuva',barycentric,triangles)
    a=triangles[:,1,:2]-triangles[:,0,:2];b=triangles[:,2,:2]-triangles[:,0,:2]
    determinant=jnp.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])
    weights=determinant[:,None,None]*(1-u)*rule.weights[:,None]*rule.weights[None,:]*points[:,:,:,2]
    normalization=jnp.sum(weights)
    valid=jnp.all(jnp.isfinite(triangles))&jnp.all(grid.density>=0)&jnp.all(jnp.diff(grid.momentum)>0)&jnp.all(jnp.diff(grid.removal)>0)&(normalization>0)&jnp.isfinite(normalization)
    return JointRule(points[:,:,:,0].reshape(-1),points[:,:,:,1].reshape(-1),jnp.where(valid,weights/normalization,jnp.nan).reshape(-1),jnp.where(valid,normalization,jnp.nan),valid)


def moments(grid,rule):
    """[1,p,w,p²,w²,p*w]; degree-3 integrands are exact at rule order >=3."""
    nodes=joint_rule(grid,rule);p,w=nodes.momentum,nodes.removal
    return jnp.stack([jnp.dot(nodes.weights,value) for value in (jnp.ones_like(p),p,w,p*p,w*w,p*w)])
