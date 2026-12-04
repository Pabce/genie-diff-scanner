"""DIS nuclear integral with x outside the native momentum histogram.

GRV/BY structure functions are evaluated once per outer x node and reused at
all momentum panels. W, Wo, angular support and native spline knots remain
live boundaries. Accept only after value and all-column derivative refinement.
"""
from dataclasses import dataclass
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.grv98 import diagonal_crossings
from genie_diff_scanner.models import nuclear_c12,dis_em,inelastic_bound as b
from genie_diff_scanner.models.inelastic_common import mass
from genie_diff_scanner.observables import angular_c12 as angular,inelastic_c12 as f
from genie_diff_scanner.observables.shared_c12 import SharedParameters

@dataclass(frozen=True)
class Rules:
    x: int = 4
    momentum: int = 2
    phi: int = 4
    join_stride: int = 16
    histogram_stride: int = 16
    uniform_x: int = 8
    normalization: int = 256
    def __post_init__(self):
        if min(self.x,self.momentum,self.phi)<2 or min(self.join_stride,self.histogram_stride,self.uniform_x)<1:raise ValueError('Invalid DIS-x quadrature rule')

class XData(NamedTuple):
    x: object
    weight: object
    structure: object
    probability: object
    atom: object


def mass_squared(p,pn,n):
    mt=p.nuclear.target_mass;mr=jnp.asarray(p.nuclear.remnant_masses)[int(n)]
    er=jnp.sqrt(mr*mr+pn*pn)
    return (mt-mr)**2-2*mt*pn*pn/(er+mr)


def momentum_from_mass_squared(p,m2,n):
    mt=p.nuclear.target_mass;mr=jnp.asarray(p.nuclear.remnant_masses)[int(n)]
    delta=(mt-mr)**2-m2
    return jnp.where(delta>=0,f._positive_sqrt(delta*mr/mt+(delta/(2*mt))**2),0.)


def cosine_roots(p,point,x,n):
    """Stable nonnegative roots at cos(gamma)=+/-1."""
    _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point)
    mt=p.nuclear.target_mass;mr=jnp.asarray(p.nuclear.remnant_masses)[int(n)]
    aa=mt*q0-q2/(2*x);bb=q0*jnp.sqrt(aa*aa+q2*mr*mr)
    cc=(aa-q0*mr)*(aa+q0*mr);sign=jnp.array([-1.,1.])
    linear=aa[...,None]*q3*sign
    large=linear+jnp.where(linear>=0,bb[...,None],-bb[...,None])
    r1=large/q2;r2=cc[...,None]/jnp.where(abs(large)>1e-30,large,1.)
    roots=jnp.stack([r1,r2],axis=-1)
    residual=aa[...,None,None]-q0*jnp.sqrt(mr*mr+roots*roots)-sign[None,:,None]*roots*q3
    valid=(roots>=0)&(abs(residual)<1e-8*(1+abs(aa[...,None,None])))
    return jnp.where(valid,roots,0.).reshape(x.shape+(4,))


def x_boundaries(grid,p,point,n,pgrid,rule):
    _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point);pdg=mass(p.common,n)
    top=pgrid[-1];en=nuclear_c12.bound_energy(p.nuclear,top,n)
    lo=jnp.clip(q2/jnp.maximum(2*(en*q0+top*q3),1e-30),1e-8,1.)
    floor=p.common.neutron_mass+p.common.charged_pion_mass
    m0=jnp.sqrt(mass_squared(p,0.,n));mtop=jnp.sqrt(mass_squared(p,top,n))
    hi=jnp.minimum(1.,q2/(floor*floor-m0*m0+q2))
    hi=jnp.maximum(lo,jnp.minimum(hi,q2/(q2+mtop/pdg*((floor+.001)**2-pdg*pdg))))
    xi=jnp.r_[grid.x,diagonal_crossings(grid,jnp.maximum(q2,p.dis.pdf_q2_min))]
    yy=2*(q2+p.dis.b)/xi-2*p.dis.a;den=yy*yy-4*p.common.proton_mass**2*q2
    pdf=jnp.where((yy>0)&(den>0),2*q2*yy/jnp.where(den>0,den,1.),1.)
    sample=jnp.r_[0.,pgrid[::rule.histogram_stride],top]
    ms=jnp.sqrt(mass_squared(p,sample,n));es=nuclear_c12.bound_energy(p.nuclear,sample,n)
    denom=2*(es[:,None]*q0+sample[:,None]*q3*jnp.array([-1.,1.]))
    cosx=q2/jnp.where(denom>0,denom,1e-30)
    physical=q2/(floor*floor-ms*ms+q2)
    outer=q2/(q2+ms/pdg*(p.common.wcut**2-pdg*pdg))
    full=jnp.linspace(floor+.001,p.common.wcut+.1,300)
    features=jnp.r_[p.common.neutron_mass+jnp.arange(2,18)*p.common.charged_pion_mass,p.common.wcut]
    near=jnp.clip(jnp.searchsorted(full,features)[:,None]+jnp.arange(-2,3),0,299).ravel()
    knots=full[jnp.r_[jnp.arange(0,300,rule.join_stride),299,near]]
    joins=q2/(q2+jnp.array([m0,mtop])[:,None]/pdg*(knots[None,:]**2-pdg*pdg))
    edges=jnp.r_[lo,hi,jnp.linspace(lo,hi,rule.uniform_x+1),pdf,p.nuclear_dis.x_cap,cosx.ravel(),physical,outer,joins.ravel()]
    return jnp.sort(jnp.clip(edges,lo,hi))


def momentum_boundaries(p,point,x,n,pgrid,join):
    _,_,_,_,q2,_=b.lab_kinematics(p.common,*point);pdg=mass(p.common,n)
    dd=q2*(1/x-1);floor=p.common.neutron_mass+p.common.charged_pion_mass
    wo=jnp.r_[floor+.001,p.common.wcut,join.x]
    wanted=pdg*dd[:,None]/(wo[None,:]**2-pdg*pdg)
    roots=momentum_from_mass_squared(p,wanted*wanted,n)
    physical=momentum_from_mass_squared(p,floor*floor-dd,n)
    cos=cosine_roots(p,point,x,n)
    edges=jnp.concatenate([jnp.broadcast_to(pgrid,(len(x),len(pgrid))),roots,physical[:,None],cos],axis=1)
    return jnp.sort(jnp.clip(edges,pgrid[0],pgrid[-1]),axis=1)


def supported(p,point,x,pn,n):
    _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point);pdg=mass(p.common,n)
    en=nuclear_c12.bound_energy(p.nuclear,pn,n);m2=mass_squared(p,pn,n)
    dd=q2*(1/x-1);w2=m2+dd;wo2=pdg*pdg+pdg/jnp.sqrt(m2)*dd
    floor=p.common.neutron_mass+p.common.charged_pion_mass
    tt=(2*en*q0-q2/x)/(2*pn*q3)
    return (abs(tt)<1)&(w2>=floor*floor)&(wo2>(floor+.001)**2)


class DisXFold:
    """Sparse staged AD for reordered DIS; interface matches SparseFold."""
    def __init__(self,model,bound,rule=Rules(),shared_factory=None,x_chunk=64):
        self.model,self.bound,self.rule=model,bound,rule
        self.component='dis';self.x_chunk=x_chunk
        from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
        self.xr=gauss_legendre(rule.x);self.pr=gauss_legendre(rule.momentum)
        self.angular_rule=f.rules(rule.momentum,rule.x,rule.phi,rule.normalization)
        self.shared_factory=shared_factory or SharedParameters(bound,self.angular_rule.normalization)
        n=bound.fixed.inelastic.nuclear
        peak=n.density_a*np.sqrt(max(0.,1-1/n.density_alpha));top=float(nuclear_c12.fermi_momentum(n,peak))+.002
        self.pgrid=jnp.arange(1,int(np.ceil(top*1000))+1,dtype=jnp.float64)/1000
        def edges(z,point,n):return x_boundaries(model.pdf,bound.unpack(z).inelastic,point,n,self.pgrid,rule)
        self.edges=jax.jit(edges,static_argnums=2)
        def data(z,point,n,ids):
            p=bound.unpack(z).inelastic;edge=edges(z,point,n);lo=edge[ids];width=edge[ids+1]-lo
            x=(lo[:,None]+width[:,None]*self.xr.nodes).ravel();w=(width[:,None]*self.xr.weights).ravel()
            q2=b.lab_kinematics(p.common,*point)[4]
            sf=jax.vmap(lambda xx:jnp.asarray(dis_em.structure_functions(model.pdf,p.dis,p.common,xx,q2,n)))(x)
            prob,atom=nuclear_c12.momentum_weights(p.nuclear)
            return XData(x,w,sf,prob,atom)
        self.data=jax.jit(data,static_argnums=2)
        self.data_jac=jax.jit(lambda z,point,n,ids:(data(z,point,n,ids),jax.jacfwd(data)(z,point,n,ids)),static_argnums=2)
        self.pedges=jax.jit(lambda z,point,n,x,shared:momentum_boundaries(bound.unpack(z).inelastic,point,x,n,self.pgrid,shared.joins[int(n)]),static_argnums=2)
        self.support=jax.jit(lambda z,point,x,pn,n:supported(bound.unpack(z).inelastic,point,x,pn,n),static_argnums=4)
        def kernel(z,point,n,data,shared,panels):
            p=bound.unpack(z).inelastic;xs=data.x
            edges=momentum_boundaries(p,point,xs,n,self.pgrid,shared.joins[int(n)])
            lower=jnp.take_along_axis(edges,panels,axis=1);width=jnp.take_along_axis(edges,panels+1,axis=1)-lower
            pn=lower[:,:,None]+width[:,:,None]*self.pr.nodes
            idx=jnp.clip(jnp.floor(pn*1000).astype(int)-1,0,len(data.probability)-1)
            weight=width[:,:,None]*self.pr.weights*1000*data.probability[idx]*data.weight[:,None,None]
            x=jnp.broadcast_to(xs[:,None,None],pn.shape);q2=b.lab_kinematics(p.common,*point)[4]
            w=jnp.sqrt(mass_squared(p,pn,n)+q2*(1/x-1))
            structure=jnp.broadcast_to(data.structure[:,None,None,:],pn.shape+(3,))
            def at(pp,ww,sf):return angular.dis_node_from_structure(p,point,pp,ww,n,self.angular_rule,shared.joins[int(n)],sf,certified=True)
            value=jax.vmap(at)(pn.ravel(),w.ravel(),structure.reshape((-1,3))).reshape(pn.shape)
            # |dW/dx| = Q2/(2 W x^2). Endpoint derivatives remain in AD.
            return jnp.sum(jnp.where(weight!=0,weight*value*q2/(2*w*x*x),0.))
        self.kernel=jax.jit(kernel,static_argnums=2)
        self.kernel_vg=jax.jit(jax.value_and_grad(kernel,argnums=(0,3,4)),static_argnums=2)
        def atom(z,point,n,data,shared):
            p=bound.unpack(z).inelastic
            return data.atom*b.state(model.pdf,p,p.nuclear,p.nuclear_dis,*point,jnp.zeros(3),n,shared.norms,shared.joins[int(n)])[1]
        self.atom=jax.jit(atom,static_argnums=2)
        self.atom_vg=jax.jit(jax.value_and_grad(atom,argnums=(0,3,4)),static_argnums=2)

    def evaluate(self,z,point,gradient=True,shared=None):
        z=np.asarray(z);point=jnp.asarray(point);c=self.bound.fixed.inelastic.common
        e,ep,co=map(float,point)
        if not(e>=ep>c.electron_mass and abs(co)<=1):raise ValueError('Invalid kinematics')
        if float(b.lab_kinematics(c,*point)[4])<c.q2_min:return np.zeros(2),np.zeros((2,len(z))),[]
        shared=shared or self.shared_factory.prepare(z,gradient)
        if not np.array_equal(shared.z,z) or (gradient and shared.jacobian is None):raise ValueError('Stale shared parameters')
        value=0.;jac=np.zeros(len(z));counts=[]
        scot=[np.zeros_like(np.asarray(x)) for x in jax.tree.leaves(shared.values)]
        for n in (False,True):
            edge=np.asarray(self.edges(z,point,n));ids=np.flatnonzero(np.diff(edge)>1e-15)
            if not len(ids):continue
            cap=2**int(np.ceil(np.log2(len(ids))));zero=int(np.flatnonzero(np.diff(edge)==0)[0])
            ids=np.r_[ids,np.full(cap-len(ids),zero)]
            if gradient:data,dj=self.data_jac(z,point,n,jnp.asarray(ids));dj=[np.asarray(x) for x in jax.tree.leaves(dj)]
            else:data=self.data(z,point,n,jnp.asarray(ids));dj=None
            dcot=[np.zeros_like(np.asarray(x)) for x in jax.tree.leaves(data)]
            if gradient:
                av,(ag,ac,asc)=self.atom_vg(z,point,n,data,shared.values);jac+=np.asarray(ag)
                for target,part in zip(dcot,jax.tree.leaves(ac)):target+=np.asarray(part)
                for target,part in zip(scot,jax.tree.leaves(asc)):target+=np.asarray(part)
            else:av=self.atom(z,point,n,data,shared.values)
            value+=float(av)
            edges=np.asarray(self.pedges(z,point,n,data.x,shared.values));mid=(edges[:,:-1]+edges[:,1:])/2
            ix=np.clip(np.floor(mid*1000).astype(int)-1,0,len(data.probability)-1)
            active=(np.diff(edges,axis=1)>1e-15)&(np.asarray(data.probability)[ix]>0)&(np.asarray(data.weight)[:,None]>0)
            active&=np.asarray(self.support(z,point,data.x[:,None],jnp.asarray(mid),n))
            counts.append(int(active.sum())*self.rule.momentum)
            for start in range(0,len(data.x),self.x_chunk):
                stop=min(start+self.x_chunk,len(data.x));rows=np.arange(start,stop)
                panelids=[np.flatnonzero(a) for a in active[start:stop]];count=max(map(len,panelids))
                if count==0:continue
                capacity=2**int(np.ceil(np.log2(count)));zeros=np.argmax(np.diff(edges[start:stop],axis=1)==0,axis=1)
                panels=np.stack([np.r_[r,np.full(capacity-len(r),zz)] for r,zz in zip(panelids,zeros)])
                if gradient:
                    partdata=XData(data.x[start:stop],data.weight[start:stop],data.structure[start:stop],data.probability,data.atom)
                    val,(direct,dc,sc)=self.kernel_vg(z,point,n,partdata,shared.values,jnp.asarray(panels));jac+=np.asarray(direct)
                    for k,(target,part) in enumerate(zip(dcot,jax.tree.leaves(dc))):
                        if k<3:target[start:stop]+=np.asarray(part)
                        else:target+=np.asarray(part)
                    for target,part in zip(scot,jax.tree.leaves(sc)):target+=np.asarray(part)
                else:
                    partdata=XData(data.x[start:stop],data.weight[start:stop],data.structure[start:stop],data.probability,data.atom)
                    val=self.kernel(z,point,n,partdata,shared.values,jnp.asarray(panels))
                value+=float(val)
            if gradient:
                for cot,deriv in zip(dcot,dj):jac+=cot.ravel()@deriv.reshape((-1,len(z)))
        if gradient:
            for cot,deriv in zip(scot,shared.jacobian):jac+=cot.ravel()@deriv.reshape((-1,len(z)))
        return np.array([0.,value]),np.stack([np.zeros(len(z)),jac]),counts
