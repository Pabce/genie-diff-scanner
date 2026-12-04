"""RES primitives over the exact native C12 momentum histogram.

Only fixed-input physics is prepared. The primitive is evaluated at live Wcut
and resonance caps, with live normalizations, Omega/Mv, scales and R0 weights.
Hermite interpolation is a numerical approximation: independent preparation
levels must validate both values and derivatives before predictions are accepted.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
from typing import NamedTuple
from functools import lru_cache
import hashlib,json,time
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_c12,res_em,res_basis,inelastic_bound as b
from genie_diff_scanner.models import inelastic_common,tensor_em
from genie_diff_scanner.observables import angular_c12 as angular
from genie_diff_scanner.observables import inelastic_c12 as f
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
from genie_diff_scanner.numerics import moving_boundary


@dataclass(frozen=True)
class Settings:
    subdivisions: int = 8
    momentum: int = 3
    w: int = 8
    phi: int = 6
    batch: int = 128

    def __post_init__(self):
        if any(isinstance(x,bool) or not isinstance(x,int) for x in asdict(self).values()):
            raise ValueError('RES primitive numerical settings must be integers')
        if self.subdivisions<1 or min(self.momentum,self.w,self.phi)<2 or self.batch<1:
            raise ValueError('Invalid RES primitive numerical settings')


class Prepared(NamedTuple):
    edges: object             # species, bin, W knot
    cumulative: object        # species, bin, W knot, nonzero coefficient
    density: object           # derivative of cumulative at each W knot
    bins: object              # native i=1,...; physical bin [i/1000,(i+1)/1000]
    point: object
    fixed: object             # explicit fixed-dependency signature
    powers: object            # species, nonzero coefficient -> Omega basis
    resonances: object        # species, nonzero coefficient -> resonance


def signature(p):
    """Fixed RES dependencies; every currently reviewed XML control excluded.

    DIS and tensor inputs do not enter RES at all. A changed nuclear mass,
    density shape, common constant or resonance mass/width invalidates the plan.
    """
    trees=(p.common._replace(wcut=0.),
           p.res._replace(scale=1.,mv=1.,omega=1.,nwidths=(1.,1.,1.)),
           p.nuclear._replace(r0=1.))
    return jnp.concatenate([jnp.ravel(jnp.asarray(x)) for x in jax.tree.leaves(trees)])


def momentum_interval(p,point,w,neutron):
    """Analytic inverse of the off-shell W±(p) support, before bin clipping.

    A-2 B sqrt(Mrem^2+p^2)±2p q3=W^2. For B^2>q3^2 and positive D,
    the two positive roots give a single allowed momentum interval.
    """
    _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point)
    ma=p.nuclear.target_mass;mr=jnp.asarray(p.nuclear.remnant_masses)[jnp.asarray(neutron,dtype=int)]
    aa=ma*ma+mr*mr+2*ma*q0-q2;bb=ma+q0;cc=bb*bb-q3*q3
    dd=(aa-w*w)/2;disc=dd*dd-cc*mr*mr
    root=jnp.sqrt(jnp.maximum(disc,0.))
    low=jnp.abs(dd*q3-bb*root)/cc;high=(dd*q3+bb*root)/cc
    valid=(cc>0)&(dd>0)&(disc>=0)
    return jnp.where(valid,low,0.),jnp.where(valid,high,0.)


def bin_density(p,point,bin_number,w,neutron,rule):
    """Unnormalized RES density dC/dW in one exact native histogram bin."""
    lo,hi=momentum_interval(p,point,w,neutron)
    lo=jnp.maximum(lo,bin_number/1000.)
    hi=jnp.maximum(lo,jnp.minimum(hi,(bin_number+1)/1000.))
    pn=lo+(hi-lo)*rule.momentum.nodes
    values=jax.vmap(lambda pp:angular.res_channels(p,point,pp,w,neutron,rule))(pn)
    value=1000*(hi-lo)*jnp.tensordot(rule.momentum.weights,values,axes=(0,0))
    return jnp.where(hi>lo,value,jnp.zeros((4,18)))


def _edges(p,point,bins,neutron,subdivisions):
    """Split at every bin edge entering/leaving W support and its stationary W+."""
    _,_,q0,q3,q2,_=map(np.asarray,b.lab_kinematics(p.common,*point))
    ma=float(p.nuclear.target_mass);mr=float(p.nuclear.remnant_masses[int(neutron)])
    bb=ma+q0;cc=bb*bb-q3*q3
    if cc<=0:raise ValueError('RES primitive inverse requires timelike total target/lepton transfer')
    lo=bins/1000.;hi=(bins+1)/1000.;turn=np.clip(q3*mr/np.sqrt(cc),lo,hi)
    def limits(pn,sign):
        energy=ma-np.sqrt(mr*mr+pn*pn)
        return np.sqrt(np.maximum(0.,energy*energy-pn*pn+2*energy*q0-q2+sign*2*pn*q3))
    floor=max(float(p.common.neutron_mass)+2e-6,
              float(p.common.proton_mass+p.common.neutron_mass)/2+float(p.common.neutral_pion_mass))
    lower=np.maximum(floor,limits(hi,-1))
    upper=np.maximum(lower,limits(turn,1))
    features=np.stack([lower,upper,limits(lo,-1),limits(hi,-1),limits(lo,1),limits(hi,1),limits(turn,1)],axis=1)
    features=np.sort(np.clip(features,lower[:,None],upper[:,None]),axis=1)
    t=np.arange(subdivisions)/subdivisions
    nodes=(features[:,:-1,None]+np.diff(features,axis=1)[:,:,None]*t).reshape(len(bins),-1)
    nodes=np.concatenate([nodes,upper[:,None]],axis=1)
    unique=[np.unique(row) for row in nodes];size=max(2,max(map(len,unique)))
    return np.array([np.pad(row,(0,size-len(row)),mode='edge') for row in unique])


def coefficient_indices(c,neutron):
    """Exact-zero angular coefficient sparsity, certified by regression tests."""
    mask=np.zeros((4,18),dtype=bool)
    for w,q2 in ((1.17,.123),(1.43,.437),(1.91,.91)):
        mask|=np.any(np.asarray(res_basis.energy_coefficients(c,w,q2,neutron))!=0.,axis=0)
    return np.nonzero(mask)


def _digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save(path,data):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def _source_identity():
    return {Path(m.__file__).name:_digest(m.__file__) for m in
            (angular,res_basis,res_em,nuclear_c12,b,f,inelastic_common,tensor_em,moving_boundary)}|{'res_cumulative.py':_digest(__file__)}


def prepare_point(p,point,directory,settings=Settings()):
    """Prepare or resume one point; numerical settings and fixed inputs are locked.

    Partial batches are memory-mapped and flushed before the progress receipt is
    advanced. Completed points reload their verified NPZ. Files are per point;
    callers control how many plans remain resident rather than allocating a
    dataset-by-bin-by-resonance-by-W product at once.
    """
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    point=np.asarray(point,dtype=float)
    if point.shape!=(3,) or not np.isfinite(point).all() or not point[0]>=point[1]>p.common.electron_mass or abs(point[2])>1:
        raise ValueError('Invalid primitive point kinematics')
    sig=np.asarray(signature(p))
    peak=p.nuclear.density_a*np.sqrt(max(0.,1-1/p.nuclear.density_alpha))
    maximum=float(nuclear_c12.fermi_momentum(p.nuclear,peak))
    bins=np.arange(1,int(np.floor(maximum*999))+1)
    if not len(bins) or maximum>=.99:raise ValueError('Unsupported native momentum support')
    ident=dict(point=point.tolist(),fixed=sig.tolist(),settings=asdict(settings),bins=bins.tolist(),sources=_source_identity(),jax=jax.__version__,numpy=np.__version__)
    ip=directory/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=ident:raise ValueError('RES preparation dependency or numerical setting changed')
    if not ip.exists() and any(directory.iterdir()):raise ValueError('Unidentified primitive output; use a fresh directory')
    _save(ip,ident)
    final=directory/'prepared.npz';receipt=directory/'receipt.json'
    if receipt.exists():
        if _digest(final)!=json.loads(receipt.read_text())['sha256']:raise ValueError('RES primitive checkpoint changed')
        return load(directory)
    rule=f.rules(settings.momentum,settings.w,settings.phi)
    q2=float(b.lab_kinematics(p.common,*point)[4]);all_edges=[];all_c=[];all_d=[];powers=[];resonances=[]
    began=time.perf_counter()
    for neutron in (False,True):
        edges=_edges(p,point,bins,neutron,settings.subdivisions);all_edges.append(edges)
        power,resonance=coefficient_indices(p.common,neutron);powers.append(power);resonances.append(resonance)
        entries=len(power)
        # All operations below depend only on the declared fixed signature.
        def density(i,w):return bin_density(p,jnp.asarray(point),i,w,neutron,rule)[power,resonance]
        sample=jax.jit(jax.vmap(density))
        def integral(i,lo,hi):
            ws=lo+(hi-lo)*rule.w.nodes
            return (hi-lo)*jnp.tensordot(rule.w.weights,jax.vmap(lambda w:density(i,w))(ws),axes=(0,0))
        integrate=jax.jit(jax.vmap(integral))
        shape=edges.shape;d=np.zeros(shape+(entries,));areas=np.zeros((len(bins),shape[1]-1,entries))
        # Unique endpoint rows avoid evaluating duplicate zero-width partitions.
        pairs=np.c_[np.repeat(bins,shape[1]),edges.ravel()]
        unique,inverse=np.unique(pairs,axis=0,return_inverse=True)
        ii,jj=np.nonzero(np.diff(edges,axis=1)>1e-15)
        tasks=[('density',unique, sample),('area',np.c_[bins[ii],edges[ii,jj],edges[ii,jj+1]],integrate)]
        outputs={}
        for label,inputs,fn in tasks:
            if not len(inputs):outputs[label]=np.zeros((0,entries));continue
            output=directory/f'{int(neutron)}-{label}.npy';state=directory/f'{int(neutron)}-{label}.json'
            if state.exists():
                done=json.loads(state.read_text())['completed'];array=np.lib.format.open_memmap(output,mode='r+')
                if array.shape!=(len(inputs),entries):raise ValueError('Partial primitive shape changed')
            else:
                done=0;array=np.lib.format.open_memmap(output,mode='w+',dtype=np.float64,shape=(len(inputs),entries))
                _save(state,dict(completed=0,total=len(inputs)))
            last=time.monotonic()
            for start in range(done,len(inputs),settings.batch):
                stop=min(start+settings.batch,len(inputs));chunk=inputs[start:stop]
                padded=np.pad(chunk,((0,settings.batch-len(chunk)),(0,0)),mode='edge')
                result=np.asarray(fn(*[jnp.asarray(x) for x in padded.T]))[:len(chunk)] if q2>=p.common.q2_min else np.zeros((len(chunk),entries))
                if not np.isfinite(result).all():raise RuntimeError(f'Nonfinite RES primitive {label}, species {neutron}, rows {start}:{stop}')
                array[start:stop]=result;array.flush();_save(state,dict(completed=stop,total=len(inputs)))
                if stop==len(inputs) or time.monotonic()-last>10:
                    print(f'RES primitive species={int(neutron)} {label}: {stop}/{len(inputs)} ({time.perf_counter()-began:.1f} s)',flush=True);last=time.monotonic()
            outputs[label]=np.asarray(array)
        d[:]=outputs['density'][inverse].reshape(d.shape);areas[ii,jj]=outputs['area']
        cumulative=np.concatenate([np.zeros((len(bins),1,entries)),np.cumsum(areas,axis=1)],axis=1)
        all_c.append(cumulative);all_d.append(d)
    # Both species have the same conservative bin layout; W+-turn features can
    # nevertheless produce different row lengths. Pad only with flat tails.
    length=max(x.shape[1] for x in all_edges)
    all_edges=[np.pad(x,((0,0),(0,length-x.shape[1])),mode='edge') for x in all_edges]
    all_c=[np.pad(x,((0,0),(0,length-x.shape[1]),(0,0)),mode='edge') for x in all_c]
    all_d=[np.pad(x,((0,0),(0,length-x.shape[1]),(0,0)),mode='edge') for x in all_d]
    arrays=dict(edges=np.asarray(all_edges),cumulative=np.asarray(all_c),density=np.asarray(all_d),bins=bins,point=point,fixed=sig,powers=np.asarray(powers),resonances=np.asarray(resonances))
    temp=final.with_suffix('.tmp.npz');np.savez(temp,**arrays);temp.replace(final)
    _save(receipt,dict(sha256=_digest(final),seconds=time.perf_counter()-began,bytes=final.stat().st_size,settings=asdict(settings),status='prepared_unqualified',requires='value and derivative refinement at current parameters'))
    return Prepared(*(jnp.asarray(arrays[name]) for name in Prepared._fields))


def load(directory):
    directory=Path(directory);path=directory/'prepared.npz';receipt=json.loads((directory/'receipt.json').read_text())
    if _digest(path)!=receipt['sha256']:raise ValueError('RES primitive checkpoint changed')
    ident=json.loads((directory/'identity.json').read_text())
    if ident['sources']!=_source_identity():raise ValueError('RES primitive implementation changed')
    with np.load(path) as data:return Prepared(*(jnp.asarray(data[name]) for name in Prepared._fields))


def primitives(plan,upper):
    """Cumulative values at live per-resonance upper bounds, S x B x entries."""
    edges=plan.edges
    endpoint=upper[plan.resonances.astype(int)]
    indices=jax.vmap(lambda rows,u:jax.vmap(lambda row:jnp.searchsorted(row,u,side='right'))(rows))(edges,endpoint)-1
    indices=jnp.clip(indices,0,edges.shape[-1]-2)
    lo=jnp.take_along_axis(edges,indices,axis=2);hi=jnp.take_along_axis(edges,indices+1,axis=2)
    width=hi-lo;t=jnp.clip((endpoint[:,None,:]-lo)/jnp.where(width>0,width,1.),0.,1.)
    def gather(array,index):
        array=jnp.transpose(array,(0,1,3,2))
        return jnp.take_along_axis(array,index[:,:,:,None],axis=3)[:,:,:,0]
    c0=gather(plan.cumulative,indices);c1=gather(plan.cumulative,indices+1)
    d0=gather(plan.density,indices);d1=gather(plan.density,indices+1)
    h=width
    value=(2*t**3-3*t**2+1)*c0+(t**3-2*t**2+t)*h*d0+(-2*t**3+3*t**2)*c1+(t**3-t**2)*h*d1
    value=jnp.where(endpoint[:,None,:]<=edges[:,:,:1],0.,value)
    total=plan.cumulative[:,:,-1,:]
    return jnp.where(endpoint[:,None,:]>=edges[:,:,-1:],total,value)


def atom(p,point,norms):
    """Exact native empty-grid p=0 atom, including its unsmoothed cut jumps."""
    c=p.common;ki,kf,q0,q3,q2,_=b.lab_kinematics(c,*point);e=point[0]
    _,probability=nuclear_c12.momentum_weights(p.nuclear)
    values=[]
    for n in (False,True):
        en=nuclear_c12.bound_energy(p.nuclear,0.,n);w=jnp.sqrt(jnp.maximum(en*en+2*en*q0-q2,1e-30))
        allowed=(q2>=c.q2_min)&(w>c.neutron_mass+2e-6)&(e>b.minimum_energy(c,en,w,q2,n,False))
        rr=jnp.sum(res_em.raw_channels(p.res,c,e,w,q2,n,norms))
        values.append(jnp.where(allowed,6*2*en*ki*kf/w*rr,0.))
    return probability*jnp.sum(jnp.stack(values))


def value(plan,p,normalization_rule):
    """Unchecked RES in nb/(GeV unit cosine); mismatched fixed inputs -> NaN."""
    r=p.res;c=p.common;q2=b.lab_kinematics(c,*plan.point)[4]
    def calculate():
        norms=res_em.normalizations(r,c,normalization_rule)
        upper=jnp.minimum(c.wcut,jnp.asarray(r.masses)+jnp.asarray(r.widths)*jnp.minimum(jnp.asarray(r.nwidths)[jnp.asarray(res_em.INDEX)],r.nwidths[1]))
        terms=primitives(plan,upper)
        weights,_=nuclear_c12.momentum_weights(p.nuclear)
        powers=jnp.asarray([r.omega,1.,1/r.omega,1/r.omega**2])
        factors=powers[plan.powers.astype(int)]/norms[plan.resonances.astype(int)]
        continuous=jnp.sum(terms*weights[plan.bins.astype(int)-1][None,:,None]*factors[:,None,:])
        continuous*=r.scale/(1+q2/r.mv**2)**4
        return continuous+atom(p,plan.point,norms)
    # Avoid differentiating undefined Q2=0 expressions even on an empty branch.
    result=jax.lax.cond(q2>=c.q2_min,calculate,lambda:jnp.asarray(0.))
    valid=jnp.all(signature(p)==plan.fixed)&res_em.parameters_valid(r,c)&nuclear_c12.valid(p.nuclear,c)&(result>=0)
    return jnp.where(valid,result,jnp.nan)


@lru_cache(maxsize=16)
def _compiled(bound,normalization):
    rule=gauss_legendre(normalization)
    fn=lambda z,plan:value(plan,bound.unpack(z).inelastic,rule)
    return jax.jit(fn),jax.jit(jax.value_and_grad(fn))


class CumulativeFold:
    """Point-specific adapter matching SparseFold's two-component convention."""
    def __init__(self,bound,plan,normalization=256):
        if not np.array_equal(np.asarray(signature(bound.fixed.inelastic)),np.asarray(plan.fixed)):
            raise ValueError('RES primitive fixed dependencies do not match bound parameters')
        self.bound,self.plan=bound,plan
        self.fn,self.vg=_compiled(bound,normalization)

    def evaluate(self,z,point,gradient=True,shared=None):
        if not np.array_equal(np.asarray(point),np.asarray(self.plan.point)):raise ValueError('RES primitive point mismatch')
        if gradient:v,g=self.vg(z,self.plan)
        else:v=self.fn(z,self.plan);g=np.zeros(len(z))
        return np.array([float(v),0.]),np.stack([np.asarray(g),np.zeros(len(z))]),[]


def compare_levels(coarse,fine,z,sigma,limit=.01):
    """Current-vector component value/scaled-gradient error estimate, not a bound."""
    a,ga,_=coarse.evaluate(z,coarse.plan.point,True);bval,gb,_=fine.evaluate(z,fine.plan.point,True)
    dv=float(np.max(abs(a-bval))/sigma);dg=float(np.max(abs(ga-gb))/sigma)
    return dict(max_value_sigma=dv,max_gradient_sigma=dg,passed=bool(np.isfinite(dv+dg) and max(dv,dg)<limit),limit=limit)
