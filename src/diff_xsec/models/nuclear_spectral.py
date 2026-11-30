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


class MarginalRule(NamedTuple):
    nodes: object
    weights: object
    normalization: object
    valid: object


class BindingSupport(NamedTuple):
    has_spacelike_support: object
    touches_lightcone: object
    spacelike_probability_lower_bound: object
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


def remnant_binding_support(grid, nucleus_mass, hit_mass):
    """Exact support test for NewQEL's UseNuclearModel binding convention.

    EN>p is equivalent to F=2*MA*p+(MA+w-m)^2-MA^2 < 0 when the
    implied remnant mass is positive and MA>p. F is convex on each triangle, so its
    maximum occurs at a vertex. Any positive F at an active triangle vertex
    implies a positive-measure open invalid region, including when the density
    vanishes at that vertex but is positive elsewhere on the triangle.

    The probability bound sums only triangles whose minimum-p/minimum-w
    rectangle corner has F>0. It is a conservative bound on the initial state
    measure, not an abort-frequency estimate or a conditioning prescription.
    """
    triangles = _triangles(grid)
    p,w,density = (triangles[:,:,i] for i in range(3))
    active = jnp.sum(density,axis=-1)>0
    def residual(p,w):return 2*nucleus_mass*p+(nucleus_mass+w-hit_mass)**2-nucleus_mass**2
    maximum = jnp.max(residual(p,w),axis=-1)
    minimum = residual(jnp.min(p,axis=-1),jnp.min(w,axis=-1))
    a,b = triangles[:,1,:2]-triangles[:,0,:2],triangles[:,2,:2]-triangles[:,0,:2]
    mass = jnp.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])*jnp.sum(density,axis=-1)/6
    total = jnp.sum(mass)
    valid = (jnp.isfinite(nucleus_mass)&(nucleus_mass>0)&jnp.isfinite(hit_mass)&(hit_mass>0)&
        jnp.all(jnp.isfinite(triangles))&jnp.all(density>=0)&jnp.all((p>=0)&(p<nucleus_mass))&
        jnp.all(nucleus_mass+w-hit_mass>0)&jnp.isfinite(total)&(total>0))
    lower = jnp.sum(jnp.where(minimum>0,mass,0.))/jnp.where(valid,total,1.)
    return BindingSupport(jnp.any(active&(maximum>0)),jnp.any(active&(maximum==0)),
                           jnp.where(valid,lower,jnp.nan),valid)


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


def marginal_rule(grid, *, coordinate='momentum', order=16, boundaries=None):
    """Live Gaussian rule for an exact marginal of the triangular joint law.

    Use only when the consuming response is independent of the other variable.
    This is not a product approximation to the joint momentum/removal law.
    Within each grid interval the marginal is quadratic: integrate its two
    linear slices exactly, then use exact moments in a Stieltjes recurrence.
    An order-n rule reproduces marginal polynomials through degree 2*n-1;
    general cross sections still require independent convergence checks.
    Optional boundaries create exact marginal Gaussian pieces with one shared
    normalization. Coalescing pieces retain their limiting boundary flux in AD.
    """
    if type(order) is not int or order < 2:
        raise ValueError('Marginal Gaussian order must be an integer >= 2')
    if coordinate == 'removal':
        grid = Grid(grid.removal, grid.momentum, grid.density.T, grid.diagonals.T)
    elif coordinate != 'momentum':
        raise ValueError('Expected momentum or removal marginal')
    if boundaries is not None:
        return _partitioned_marginal(grid,order,boundaries)
    x, weights = np.polynomial.legendre.leggauss(order+1)
    u = jnp.asarray((x+1)/2)[None,:,None]
    ll,lr = grid.density[:-1,:-1,None],grid.density[1:,:-1,None]
    # Shape (primary interval, quadrature point, secondary interval).
    ll,lr = jnp.swapaxes(ll,1,2),jnp.swapaxes(lr,1,2)
    ul,ur = grid.density[:-1,1:][:,None,:],grid.density[1:,1:][:,None,:]
    rising = grid.diagonals[:,None,:]
    bottom,top = (1-u)*ll+u*lr,(1-u)*ul+u*ur
    diagonal = jnp.where(rising,(1-u)*ll+u*ur,u*lr+(1-u)*ul)
    split = jnp.where(rising,u,1-u)
    secondary_width = jnp.diff(grid.removal)[None,None,:]
    density = jnp.sum(.5*secondary_width*((bottom+diagonal)*split+
                                        (diagonal+top)*(1-split)),axis=-1)
    width = jnp.diff(grid.momentum)
    points = grid.momentum[:-1,None]+width[:,None]*jnp.asarray((x+1)/2)
    raw = width[:,None]*jnp.asarray(weights/2)*density
    total = jnp.sum(raw)
    valid = (jnp.all(jnp.isfinite(grid.density) & (grid.density >= 0)) &
             jnp.all(jnp.isfinite(points)) & jnp.all(jnp.diff(grid.momentum)>0) &
             jnp.all(jnp.diff(grid.removal)>0) & jnp.isfinite(total) & (total>0))
    left,right = grid.momentum[0],grid.momentum[-1]
    nodes = ((2*points-left-right)/(right-left)).ravel()
    probability = (raw/jnp.where(valid,total,1.)).ravel()

    def step(carry,index):
        previous,current,beta_previous,good = carry
        alpha = jnp.sum(probability*nodes*current*current)
        residual = (nodes-alpha)*current-beta_previous*previous
        norm2 = jnp.sum(probability*residual*residual)
        regular = jnp.isfinite(norm2)&(norm2>0)
        beta = jnp.sqrt(jnp.where(regular,norm2,1.))
        good &= jnp.isfinite(alpha)&(regular|(index==order-1))
        return (current,residual/beta,beta,good),(alpha,beta)

    final,(alpha,beta) = jax.lax.scan(step,
        (jnp.zeros_like(nodes),jnp.ones_like(nodes),jnp.asarray(0.),valid),jnp.arange(order))
    matrix = jnp.diag(alpha)+jnp.diag(beta[:-1],1)+jnp.diag(beta[:-1],-1)
    values,vectors = jnp.linalg.eigh(matrix)
    nodes = left+(values+1)*(right-left)/2
    weights = vectors[0]**2
    valid &= final[-1]&jnp.all(jnp.isfinite(nodes))&jnp.all(jnp.isfinite(weights))
    return MarginalRule(jnp.where(valid,nodes,jnp.nan),jnp.where(valid,weights,jnp.nan),
                        jnp.where(valid,total,jnp.nan),valid)


def _partitioned_marginal(grid,order,boundaries):
    """Gaussian pieces of the same quadratic marginal with shared normalization.

    Each piece clips the original primary intervals and evaluates their exact
    marginal polynomials at the new points. It never interpolates a sampled
    response or normalizes away a zero/unsupported part of the source law.
    """
    edges=jnp.sort(jnp.concatenate((grid.momentum[:1],grid.momentum[-1:],
        jnp.clip(jnp.asarray(boundaries),grid.momentum[0],grid.momentum[-1]))))
    x,w=np.polynomial.legendre.leggauss(order+1)
    unit=jnp.asarray((x+1)/2)
    gauss_weight=jnp.asarray(w/2)
    widths=jnp.diff(grid.momentum)
    ll,lr=grid.density[:-1,:-1,None],grid.density[1:,:-1,None]
    ll,lr=jnp.swapaxes(ll,1,2),jnp.swapaxes(lr,1,2)
    ul,ur=grid.density[:-1,1:][:,None,:],grid.density[1:,1:][:,None,:]
    secondary_width=jnp.diff(grid.removal)[None,None,:]

    def piece(interval):
        left,right=interval
        lo=jnp.maximum(grid.momentum[:-1],left)
        hi=jnp.maximum(lo,jnp.minimum(grid.momentum[1:],right))
        span=hi-lo
        points=lo[:,None]+span[:,None]*unit
        u=((points-grid.momentum[:-1,None])/widths[:,None])[:,:,None]
        bottom,top=(1-u)*ll+u*lr,(1-u)*ul+u*ur
        rising=grid.diagonals[:,None,:]
        diagonal=jnp.where(rising,(1-u)*ll+u*ur,u*lr+(1-u)*ul)
        split=jnp.where(rising,u,1-u)
        density=jnp.sum(.5*secondary_width*((bottom+diagonal)*split+
                            (diagonal+top)*(1-split)),axis=-1)
        raw=span[:,None]*gauss_weight*density
        mass=jnp.sum(raw)
        index=jnp.clip(jnp.searchsorted(grid.momentum,left,side='right')-1,0,len(widths)-1)
        # Clipping a zero-width interval uses the half derivative of max at
        # equality. Its physical limiting mass instead has the full endpoint
        # density times the signed interval-width tangent after sorting.
        mass=jnp.where(right==left,(right-left)*density[index,0],mass)

        def nonempty():
            # Retain physical endpoint abscissae even for zero-weight cells:
            # at an exact grid contact their entering mass tangent can be
            # nonzero. Clipping bounds unused powers without moving that flux.
            offset=jnp.clip(points-left,0.,right-left)
            nodes=(2*offset/(right-left)-1).ravel()
            probability=(raw/mass).ravel()

            def step(carry,index):
                previous,current,beta_previous,good=carry
                alpha=jnp.sum(probability*nodes*current*current)
                residual=(nodes-alpha)*current-beta_previous*previous
                norm2=jnp.sum(probability*residual*residual)
                regular=jnp.isfinite(norm2)&(norm2>0)
                beta=jnp.sqrt(jnp.where(regular,norm2,1.))
                good &= jnp.isfinite(alpha)&(regular|(index==order-1))
                return (current,residual/beta,beta,good),(alpha,beta)

            final,(alpha,beta)=jax.lax.scan(step,
                (jnp.zeros_like(nodes),jnp.ones_like(nodes),jnp.asarray(0.),jnp.asarray(True)),
                jnp.arange(order))
            matrix=jnp.diag(alpha)+jnp.diag(beta[:-1],1)+jnp.diag(beta[:-1],-1)
            values,vectors=jnp.linalg.eigh(matrix)
            physical=left+(values+1)*(right-left)/2
            weights=mass*vectors[0]**2
            valid=final[-1]&jnp.all(jnp.isfinite(physical))&jnp.all(jnp.isfinite(weights))
            return physical,weights,mass,valid

        # A coalesced interval has zero primal mass but may carry a boundary
        # tangent. Place that mass at its physical limiting endpoint instead
        # of dropping it; no artificial probability is introduced.
        return jax.lax.cond(mass>0,nonempty,
            lambda:(jnp.full(order,(left+right)/2),jnp.full(order,mass/order),mass,mass==0))

    nodes,weights,mass,okay=jax.lax.map(piece,(edges[:-1],edges[1:]))
    total=jnp.sum(mass)
    valid=(jnp.all(jnp.isfinite(grid.density)&(grid.density>=0))&
        jnp.all(jnp.diff(grid.momentum)>0)&jnp.all(jnp.diff(grid.removal)>0)&
        jnp.all(jnp.isfinite(edges))&jnp.all(okay)&jnp.isfinite(total)&(total>0))
    return MarginalRule(jnp.where(valid,nodes.ravel(),jnp.nan),
        jnp.where(valid,(weights/total).ravel(),jnp.nan),jnp.where(valid,total,jnp.nan),valid)
