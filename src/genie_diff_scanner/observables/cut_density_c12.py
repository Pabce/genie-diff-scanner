"""Native C12 kernels integrated into physical-W and reconstructed-Wo measures.

Only fixed dependencies may be prepared. RES scale/Mv/Omega, Wcut, AGKY and
external tensor shifts remain live in the consumer. No scanner-output fitting.
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from genie_diff_scanner.models import nuclear_c12,inelastic_bound as b,res_em,res_basis,dis_join
from genie_diff_scanner.observables import prepared_c12 as old,inelastic_c12 as f
from genie_diff_scanner.numerics import cut_measure as cm
from typing import NamedTuple


def support_roots(p,point,target,neutron,outer,top):
    """Same stationary-branch root isolation as the general nuclear fold."""
    q0,q3,q2=b.lab_kinematics(p.common,*point)[2:5]
    pdg=p.common.neutron_mass if neutron else p.common.proton_mass
    sign=jnp.array([-1.,1.])[:,None,None];target=target[None,:,None]
    def equation(pn):
        en=nuclear_c12.bound_energy(p.nuclear,pn,neutron);m2=en*en-pn*pn;m=jnp.sqrt(m2)
        w2=m2+m*(target*target-pdg*pdg)/pdg if outer else target*target
        return m2+2*en*q0-q2+sign*2*pn*q3-w2
    def derivative(pn):return jax.jvp(equation,(pn,),(jnp.ones_like(pn),))[1]
    zero=jnp.zeros((2,target.size,1));end=jnp.full_like(zero,top);sl=derivative(zero);sh=derivative(end)
    def stationary(_,ab):
        lo,hi=ab;mid=(lo+hi)/2;left=derivative(mid)*sl>0
        return jnp.where(left,mid,lo),jnp.where(left,hi,mid)
    lo,hi=jax.lax.fori_loop(0,48,stationary,(zero,end))
    turn=jnp.where(sl*sh<0,(lo+hi)/2,end)
    low=jnp.concatenate([zero,turn],axis=-1);high=jnp.concatenate([turn,end],axis=-1)
    fl=equation(low);exists=fl*equation(high)<0
    def bisect(_,ab):
        lo,hi=ab;mid=(lo+hi)/2;left=equation(mid)*fl>0
        return jnp.where(left,mid,lo),jnp.where(left,hi,mid)
    lo,hi=jax.lax.fori_loop(0,48,bisect,(low,high))
    return jnp.where(exists,(lo+hi)/2,0.).transpose(1,0,2).reshape((-1,4))


_roots=jax.jit(support_roots,static_argnames=('neutron','outer'))


def _res_node(*args):
    r,_,_,positive=old.node(*args)
    return r,positive


def _dis_node(*args):return old.node(*args)[2]


_res_nodes=jax.jit(jax.vmap(_res_node,in_axes=(None,None,None,None,None,0,0,None,None,None)),static_argnums=(7,))
_dis_nodes=jax.jit(jax.vmap(_dis_node,in_axes=(None,None,None,None,None,0,0,None,None,None)),static_argnums=(7,))


def _energy(n,pn,neutron):
    return n.target_mass-np.sqrt(n.remnant_masses[int(neutron)]**2+pn*pn)


def density(grid,p,point,targets,neutron,outer,rule,*,chunk=4096,extra_edges=None):
    """Host-batched p quadrature; exact support crossings split native bins."""
    e,ep,co=map(float,point);targets=np.asarray(targets)
    weights,atom=nuclear_c12.momentum_weights(p.nuclear);weights=np.asarray(weights)
    active=np.flatnonzero(weights>0);top=(active[-1]+2)/1000
    fixed=np.arange(1,active[-1]+3)/1000
    roots=[]
    for start in range(0,len(targets),128):
        batch=targets[start:start+128];size=len(batch)
        roots.append(np.asarray(_roots(p,point,np.pad(batch,(0,128-size),mode='edge'),neutron,outer,top))[:size])
    roots=np.concatenate(roots)
    if extra_edges is not None:roots=np.concatenate([roots,np.asarray(extra_edges)],axis=1)
    edges=np.sort(np.concatenate([np.broadcast_to(fixed,(len(targets),len(fixed))),np.clip(roots,.001,top)],axis=1),axis=1)
    width=np.diff(edges);mid=(edges[:,1:]+edges[:,:-1])/2
    en=_energy(p.nuclear,mid,neutron);m2=en*en-mid*mid;m=np.sqrt(m2)
    q0,q3,q2=map(float,b.lab_kinematics(p.common,e,ep,co)[2:5]);pdg=p.common.neutron_mass if neutron else p.common.proton_mass
    w2=m2+m*(targets[:,None]**2-pdg**2)/pdg if outer else targets[:,None]**2
    center=m2+2*en*q0-q2
    idx=np.clip(np.floor(mid*1000).astype(int)-1,0,len(weights)-1)
    keep=(width>1e-15)&(abs(center-w2)<2*mid*q3)&(weights[idx]>0)
    ii,jj=np.nonzero(keep)
    pn=(edges[ii,jj,None]+width[ii,jj,None]*np.asarray(rule.momentum.nodes)).ravel()
    ww=(width[ii,jj,None]*weights[idx[ii,jj],None]*1000*np.asarray(rule.momentum.weights)).ravel()
    groups=np.repeat(ii,len(rule.momentum.nodes));target=targets[groups]
    en=_energy(p.nuclear,pn,neutron);m=np.sqrt(en*en-pn*pn)
    physical=np.sqrt(np.maximum(m*m+m*(target*target-pdg*pdg)/pdg,1e-30)) if outer else target
    if outer:ww*=target*m/(pdg*physical)
    result=np.zeros((len(targets),1 if outer else 4));norms=res_em.normalizations(p.res,p.common,rule.normalization)
    for start in range(0,len(pn),chunk):
        end=min(start+chunk,len(pn));n=end-start
        ps=np.pad(pn[start:end],(0,chunk-n),mode='edge');ws=np.pad(physical[start:end],(0,chunk-n),mode='edge')
        if outer:value=np.asarray(_dis_nodes(grid,p,e,ep,co,ps,ws,neutron,rule,norms))[:n,None]
        else:
            r,positive=_res_nodes(grid,p,e,ep,co,ps,ws,neutron,rule,norms)
            if not np.asarray(positive)[:n].all():raise ValueError('RES helicity positivity failed')
            value=np.asarray(r)[:n]
        np.add.at(result,groups[start:end],value*ww[start:end,None])
    return result


def atom(model,params,point,neutron,rule):
    p=params.inelastic;c=p.common;e,ep,co=point
    _,weight=nuclear_c12.momentum_weights(p.nuclear)
    _,kf,q0,q3,q2,_=b.lab_kinematics(c,e,ep,co)
    en=nuclear_c12.bound_energy(p.nuclear,0.,neutron);w=jnp.sqrt(jnp.maximum(en*en+2*en*q0-q2,1e-30))
    pdg=c.neutron_mass if neutron else c.proton_mass
    wo=jnp.sqrt(jnp.maximum(pdg*pdg+(w*w-en*en)*pdg/en,1e-30))
    jac=6*weight*2*en*jnp.sqrt(e*e-c.electron_mass**2)*kf/w
    norm=res_em.normalizations(p.res,c,rule.normalization)
    r=res_basis.coefficients(p.res,c,e,w,q2,neutron,norm)*jac
    d=b.dis_raw(model.pdf,p.dis._replace(scale=1.),c._replace(wcut=0.),p.nuclear_dis,e,en,w,q2,neutron)*jac
    r=jnp.where((w>c.neutron_mass+2e-6)&(e>b.minimum_energy(c,en,w,q2,neutron,False))&(q2>=c.q2_min),r,0.)
    d=jnp.where((w>c.neutron_mass+2e-6)&(e>b.minimum_energy(c,en,w,q2,neutron,True))&(q2>=c.q2_min),d,0.)
    return np.asarray(w),np.asarray(r),np.asarray(wo),np.asarray(d)


class Prepared(NamedTuple):
    res: object
    dis: tuple
    atom_w: object
    atom_res: object
    atom_wo: object
    atom_dis: object
    q2: object


def prepare_point(model,params,point,*,momentum=4,order=6,width=.01,phi=8):
    """Gaussian panels in physical W (RES) and reconstructed Wo (DIS)."""
    p=params.inelastic;c=p.common;rule=f.rules(momentum,8,phi)
    if not bool(f.valid(p,*point)&f.join_valid(p,'scanner_cached')):raise ValueError('Invalid parameters/point')
    hi=float(old.support_ceiling(p,*point));q2=float(b.lab_kinematics(c,*point)[4])
    measures=[];atoms=[atom(model,params,point,n,rule) for n in [False,True]]
    for outer in [False,True]:
        if outer:
            measures.extend(prepare_dis(model,params,point,momentum=momentum,order=order,width=width,phi=phi))
            continue
        lo=c.neutron_mass+(c.charged_pion_mass+.001 if outer else 2e-6)
        upper=max(lo+1e-6,hi)
        edges=np.linspace(lo,upper,max(1,int(np.ceil((upper-lo)/width)))+1)
        if not outer:
            caps=np.asarray(p.res.masses)+np.minimum(np.asarray(p.res.nwidths)[np.asarray(res_em.INDEX)],p.res.nwidths[1])*np.asarray(p.res.widths)
            edges=np.unique(np.r_[edges,caps[(caps>lo)&(caps<upper)]])
        nodes,_=np.polynomial.legendre.leggauss(order)
        targets=((edges[1:]+edges[:-1])[:,None]/2+np.diff(edges)[:,None]*nodes/2).ravel()
        samples=[]
        for neutron in [False,True]:
            values=density(model.pdf,p,point,targets,neutron,outer,rule) if q2>=c.q2_min else np.zeros((len(targets),1 if outer else 4))
            samples.append(values.reshape((len(edges)-1,order,-1)))
        measures.extend([cm.prepare(edges,s) for s in samples] if outer else [cm.prepare(edges,sum(samples))])
    return Prepared(measures[0],tuple(measures[1:]),np.asarray([a[0] for a in atoms]),np.asarray([a[1] for a in atoms]),
                    np.asarray([a[2] for a in atoms]),np.asarray([a[3] for a in atoms]),np.asarray(q2))


def prepare_dis(model,params,point,*,momentum=4,order=6,width=.01,phi=8):
    """Resolve the physical pion floor in p and its images in Wo panels."""
    p=params.inelastic;c=p.common;rule=f.rules(momentum,8,phi)
    lo=c.neutron_mass+c.charged_pion_mass+.001
    hi=max(lo+1e-6,float(old.support_ceiling(p,*point)))
    edges=np.linspace(lo,hi,max(1,int(np.ceil((hi-lo)/width)))+1)
    weights,_=nuclear_c12.momentum_weights(p.nuclear);top=(np.flatnonzero(np.asarray(weights)>0)[-1]+2)/1000
    floor=c.neutron_mass+c.charged_pion_mass
    for n in [False,True]:
        # Images of native histogram edges and the intersections of the pion
        # surface with polar support. These are fixed physical breakpoints.
        pn=np.r_[np.arange(1,round(top*1000)+1)/1000,np.asarray(_roots(p,point,np.full(128,floor),n,False,top))[0]]
        en=_energy(p.nuclear,pn,n);m=np.sqrt(en*en-pn*pn);pdg=c.neutron_mass if n else c.proton_mass
        wo=np.sqrt(np.maximum(pdg*pdg+(floor*floor-m*m)*pdg/m,0.))
        edges=np.r_[edges,wo[(wo>lo)&(wo<hi)]]
    edges=np.unique(edges)
    nodes,_=np.polynomial.legendre.leggauss(order)
    targets=((edges[1:]+edges[:-1])[:,None]/2+np.diff(edges)[:,None]*nodes/2).ravel()
    result=[];q2=float(b.lab_kinematics(c,*point)[4])
    for n in [False,True]:
        pdg=c.neutron_mass if n else c.proton_mass
        bcoef=(targets*targets-pdg*pdg)/pdg
        mass=(-bcoef+np.sqrt(bcoef*bcoef+4*floor*floor))/2
        rem=p.nuclear.remnant_masses[int(n)];target=p.nuclear.target_mass
        p2=((target*target+rem*rem-mass*mass)/(2*target))**2-rem*rem
        roots=np.sqrt(np.maximum(p2,0.))[:,None]
        values=density(model.pdf,p,point,targets,n,True,rule,extra_edges=roots) if q2>=c.q2_min else np.zeros((len(targets),1))
        result.append(cm.prepare(edges,values.reshape((len(edges)-1,order,1))))
    return tuple(result)


def assemble(points):
    def stack(ms):
        cells=max(len(m.edges)-1 for m in ms);edges=[];primitive=[];cumulative=[]
        for m in ms:
            pad=cells-len(m.edges)+1
            edges.append(np.r_[m.edges,float(m.edges[-1])+np.arange(1,pad+1)])
            primitive.append(np.pad(m.primitive,((0,pad),(0,0),(0,0),(0,0))))
            cumulative.append(np.concatenate([m.cumulative,np.repeat(np.asarray(m.cumulative[-1:]),pad,axis=0)]))
        return cm.Measure(*(jnp.asarray(np.stack(a)) for a in [edges,primitive,cumulative]))
    return Prepared(stack([p.res for p in points]),tuple(stack([p.dis[n] for p in points]) for n in [0,1]),
                    *(jnp.asarray(np.stack([p[i] for p in points])) for i in range(2,7)))


def values(plan,p):
    """Per-point [RES,DIS], including moving boundaries and native atoms."""
    c=p.inelastic.common;r=p.inelastic.res;d=p.inelastic.dis;cut=c.wcut
    res=jax.vmap(lambda m:cm.prefix(m,cut)[0])(plan.res)
    res+=jnp.sum(jnp.where((plan.atom_w<cut)[...,None],plan.atom_res,0.),axis=1)
    res=(res@jnp.array([r.omega,1.,1/r.omega,1/r.omega**2]))*r.scale/(1+plan.q2/r.mv**2)**4
    dis=jnp.zeros_like(res)
    for n in [0,1]:
        spline=dis_join.build(d,c,bool(n))
        dis+=jax.vmap(lambda m:cm.joined(m,spline,cut,d.nrb_scale)[0])(plan.dis[n])
        factor=jnp.where(plan.atom_wo[:,n]<cut,d.nrb_scale*dis_join.evaluate(spline,plan.atom_wo[:,n]),1.)
        dis+=plan.atom_dis[:,n]*factor
    valid=f.join_valid(p.inelastic,'scanner_cached')
    # A native p=0 atom has a finite jump, so no ordinary derivative exists at
    # equality. Do not silently report the autodiff derivative of a boolean.
    collision=jnp.any((cut==plan.atom_w)&jnp.any(plan.atom_res!=0,axis=-1),axis=1)
    collision|=jnp.any((cut==plan.atom_wo)&(plan.atom_dis!=0),axis=1)
    return jnp.where((valid&~collision)[:,None],jnp.stack([res,dis*d.scale],axis=-1),jnp.nan)


def save_point(path,point):
    arrays={}
    for label,m in zip(('res','proton','neutron'),(point.res,*point.dis)):
        for name,array in zip(cm.Measure._fields,m):arrays[label+'_'+name]=np.asarray(array)
    arrays.update({name:np.asarray(getattr(point,name)) for name in Prepared._fields[2:]})
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as stream:np.savez(stream,**arrays)
    temp.replace(path)


def load_point(path):
    with np.load(path) as data:
        measures=[cm.Measure(*(np.array(data[label+'_'+name]) for name in cm.Measure._fields)) for label in ('res','proton','neutron')]
        return Prepared(measures[0],tuple(measures[1:]),*(np.array(data[name]) for name in Prepared._fields[2:]))
