"""Sparse evaluation of the general moving-boundary quadrature.

Only interval indices are selected on the host. Every endpoint, node, weight,
normalization and physics coefficient is recomputed inside AD. The staged
chain rule contracts exact AD partials; it is not a response approximation.
"""
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
from diff_xsec.models import dis_join,nuclear_c12,res_em,inelastic_bound as b
from diff_xsec.observables import inelastic_c12 as f,prepared_c12 as old,c12

GEOMETRY={'Wcut','MaxNWidthForN0Res','MaxNWidthForGNRes','MaxNWidthForN2Res',
          'BY-A','BY-B','PDF-Q2min','NUCL-R0'}


def dis_node(grid,p,point,pn,w,n,rule,join):
    """DIS-only angular integral; build the native join once outside all nodes."""
    c=p.common;e,ep,co=point
    ki,kf,q0,q3,q2,qvec=b.lab_kinematics(c,e,ep,co)
    en=nuclear_c12.bound_energy(p.nuclear,pn,n);m=jnp.sqrt(en*en-pn*pn)
    t=jnp.clip((m*m+2*en*q0-q2-w*w)/(2*pn*q3),-1.,1.)
    cosq=qvec[2]/q3;sinq=f._positive_sqrt(1-cosq*cosq)
    aa=(en*e-pn*t*cosq*ki)/m;bb=pn*f._positive_sqrt(1-t*t)*sinq*ki/m
    emin=b.minimum_energy(c,m,w,q2,n,True)
    low=jnp.where(bb>0,f._acos_clipped((aa-emin)/jnp.where(bb>0,bb,1.)),jnp.where(aa>emin,0.,jnp.pi))
    er=aa-bb*jnp.cos(low+(jnp.pi-low)*rule.phi.nodes)
    dd=jax.vmap(lambda energy:b.dis_raw(grid,p.dis,c,p.nuclear_dis,energy,m,w,q2,n,join))(er)
    jac=2*m*jnp.sqrt(jnp.maximum(er*er-c.electron_mass**2,0.))*kf/w
    return jnp.sum(dd*jac*rule.phi.weights)*6*(1-low/jnp.pi)*w/(2*pn*q3)


@dataclass
class Topology:
    momentum_indices: object
    panel_p: object
    panel_w: object
    active_panels: int


class SparseFold:
    def __init__(self, model, bound, rule, chunk=4096, component=None):
        self.model,self.bound,self.rule,self.chunk=model,bound,rule,chunk
        if component not in (None,'res','dis'):raise ValueError('Unknown component')
        self.component=component
        self.geometry_indices=np.array([i for i,c in enumerate(bound.controls) if c.name in GEOMETRY],dtype=int)
        def parameter(g):
            return bound.unpack(jnp.zeros(len(bound.controls)).at[self.geometry_indices].set(g)).inelastic
        def join_x(p):
            c=p.common;x=jnp.linspace(c.neutron_mass+c.charged_pion_mass+.001,c.wcut+.1,300)
            return dis_join.Spline(x,jnp.zeros(300),jnp.zeros(300))
        def momentum(g,point,n):
            p=parameter(g);return f.momentum_boundaries(model.pdf,p,*point,n,join_x(p))
        def geometry_base(g,point,n,indices):
            p=parameter(g);edges=momentum(g,point,n);i=indices//len(rule.momentum.nodes);j=indices%len(rule.momentum.nodes)
            pn=edges[i]+(edges[i+1]-edges[i])*rule.momentum.nodes[j]
            weights,_=nuclear_c12.momentum_weights(p.nuclear)
            index=jnp.clip(jnp.floor(pn*1000).astype(int)-1,0,len(weights)-1)
            pw=(edges[i+1]-edges[i])*rule.momentum.weights[j]*1000*weights[index]
            en=nuclear_c12.bound_energy(p.nuclear,pn,n);m=jnp.sqrt(en*en-pn*pn)
            _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point)
            center=m*m+2*en*q0-q2;spread=2*pn*q3
            lo=jnp.maximum(p.common.neutron_mass+2e-6,jnp.sqrt(jnp.maximum(center-spread,1e-30)))
            hi=jnp.maximum(lo,jnp.sqrt(jnp.maximum(center+spread,1e-30)))
            def boundaries(mm,l,h):
                aa,bb,dd=f._boundary_coefficients(model.pdf,p,q2,n,join_x(p))
                count=3+len(p.res.masses)
                if component=='res':aa,bb,dd=aa[:count],bb[:count],dd[:count]
                elif component=='dis':
                    aa,bb,dd=[jnp.concatenate([x[:1],x[count:]]) for x in (aa,bb,dd)]
                roots=jnp.sqrt(jnp.maximum(aa*mm*mm+bb*mm+dd,1e-30))
                return jnp.sort(jnp.clip(jnp.concatenate([jnp.array([l,h]),roots]),l,h))
            wedges=jax.vmap(boundaries)(m,lo,hi)
            return pn,pw,wedges
        def geometry(g,point,n,indices,pi,wi):
            pn,pw,edges=geometry_base(g,point,n,indices)
            lo=edges[pi,wi];width=edges[pi,wi+1]-lo
            w=lo[:,None]+width[:,None]*rule.w.nodes
            weight=pw[pi,None]*width[:,None]*rule.w.weights
            return jnp.stack([jnp.broadcast_to(pn[pi,None],w.shape).ravel(),w.ravel(),weight.ravel()])
        def kernel(z,nodes,point,n):
            p=bound.unpack(z).inelastic;c=p.common;r=p.res;d=p.dis
            norms=res_em.normalizations(r,c,rule.normalization);join=dis_join.build(d,c,n)
            q2=b.lab_kinematics(c,*point)[4]
            basis=jnp.array([r.omega,1.,1/r.omega,1/r.omega**2])*r.scale/(1+q2/r.mv**2)**4
            def at(pn,w,weight):
                if component=='dis':
                    return weight*dis_node(model.pdf,p,point,pn,w,n,rule,join)
                res,wo,dis,positive=old.node(model.pdf,p,*point,pn,w,n,rule,norms)
                rr=jnp.where(w<c.wcut,jnp.dot(res,basis),0.)
                dd=dis*d.scale*jnp.where(wo<c.wcut,d.nrb_scale*dis_join.evaluate(join,wo),1.)
                if component=='res':return jnp.where(weight==0,0.,jnp.where(positive,weight*rr,jnp.nan))
                elif component=='dis':rr=jnp.asarray(0.);positive=True
                return jnp.where(weight==0,0.,jnp.where(positive,weight*jnp.stack([rr,dd]),jnp.nan))
            return jnp.sum(jax.vmap(at)(*nodes),axis=0)
        def atom(z,point,n):
            p=bound.unpack(z).inelastic;_,weight=nuclear_c12.momentum_weights(p.nuclear)
            norms=res_em.normalizations(p.res,p.common,rule.normalization)
            join=dis_join.build(p.dis,p.common,n)
            result=weight*b.state(model.pdf,p,p.nuclear,p.nuclear_dis,*point,jnp.zeros(3),n,norms,join)
            if component=='res':result=result.at[1].set(0.)
            elif component=='dis':result=result.at[0].set(0.)
            return result
        self.momentum=jax.jit(momentum,static_argnums=2)
        self.base=jax.jit(geometry_base,static_argnums=2)
        self.geometry=jax.jit(geometry,static_argnums=2)
        self.geometry_jac=jax.jit(jax.jacfwd(geometry),static_argnums=2)
        self.kernel=jax.jit(kernel,static_argnums=3)
        self.kernel_jac=jax.jit(jax.jacrev(kernel,argnums=(0,1)),static_argnums=3)
        if component is not None:self.kernel_vg=jax.jit(jax.value_and_grad(kernel,argnums=(0,1)),static_argnums=3)
        self.atom=jax.jit(atom,static_argnums=2)
        self.atom_jac=jax.jit(jax.jacrev(atom),static_argnums=2)

    def topology(self,z,point,n):
        g=jnp.asarray(z)[self.geometry_indices];edges=np.asarray(self.momentum(g,point,n))
        p=self.bound.unpack(z).inelastic
        weights=np.asarray(nuclear_c12.momentum_weights(p.nuclear)[0])
        mid=(edges[1:]+edges[:-1])/2;index=np.clip(np.floor(mid*1000).astype(int)-1,0,len(weights)-1)
        bins=np.flatnonzero((np.diff(edges)>1e-15)&(mid>=.001)&(weights[index]>0))
        ids=(bins[:,None]*len(self.rule.momentum.nodes)+np.arange(len(self.rule.momentum.nodes))).ravel()
        if not len(ids):return None
        # A small power-of-two family prevents recompilation for each point.
        capacity=2**int(np.ceil(np.log2(len(ids))))
        padded=np.pad(ids,(0,capacity-len(ids)),mode='edge')
        _,_,wedges=self.base(g,point,n,padded);width=np.diff(np.asarray(wedges),axis=1)
        width[len(ids):]=0
        pi,wi=np.nonzero(width>1e-15);size=len(pi)
        if not size:return None
        capacity=2**int(np.ceil(np.log2(size)))
        # Repeating a zero-width interval makes harmless padded geometry.
        zero=np.argwhere(width[:len(ids)]==0)[0]
        pi=np.r_[pi,np.full(capacity-size,zero[0])];wi=np.r_[wi,np.full(capacity-size,zero[1])]
        return Topology(jnp.asarray(padded),jnp.asarray(pi),jnp.asarray(wi),size)

    def evaluate(self,z,point,gradient=True):
        """Two components and a fully chained Jacobian in scaled coordinates.

        Unchecked quadrature: the caller must validate parameters and apply a
        refinement test before accepting predictions or derivatives.
        """
        e,ep,co=map(float,point);c=self.bound.fixed.inelastic.common
        if not (e>=ep>c.electron_mass and abs(co)<=1):raise ValueError('Invalid kinematics')
        ki=np.sqrt(e*e-c.electron_mass**2);kf=np.sqrt(ep*ep-c.electron_mass**2)
        q2=2*(e*ep-ki*kf*co-c.electron_mass**2)
        if q2<c.q2_min:return np.zeros(2),np.zeros((2,len(z))),[]
        z=jnp.asarray(z);point=jnp.asarray(point);value=np.zeros(2);jac=np.zeros((2,len(z)))
        g=z[self.geometry_indices]
        counts=[]
        for n in (False,True):
            plan=self.topology(z,point,n)
            value+=np.asarray(self.atom(z,point,n))
            if gradient:jac+=np.asarray(self.atom_jac(z,point,n))
            if plan is None:continue
            args=(g,point,n,plan.momentum_indices,plan.panel_p,plan.panel_w)
            nodes=np.asarray(self.geometry(*args));counts.append(plan.active_panels*len(self.rule.w.nodes))
            geometry_jac=np.asarray(self.geometry_jac(*args)) if gradient else None
            for start in range(0,nodes.shape[1],self.chunk):
                size=min(self.chunk,nodes.shape[1]-start)
                batch=np.pad(nodes[:,start:start+size],((0,0),(0,self.chunk-size)),mode='edge')
                batch[2,size:]=0
                if self.component is not None:
                    channel=0 if self.component=='res' else 1
                    if gradient:
                        val,(explicit,geometry)=self.kernel_vg(z,batch,point,n)
                        jac[channel]+=np.asarray(explicit)
                        jac[channel,self.geometry_indices]+=np.einsum('cn,cng->g',np.asarray(geometry)[:,:size],geometry_jac[:,start:start+size,:])
                    else:val=self.kernel(z,batch,point,n)
                    value[channel]+=float(val)
                elif gradient:
                    value+=np.asarray(self.kernel(z,batch,point,n))
                    explicit,geometry=map(np.asarray,self.kernel_jac(z,batch,point,n))
                    jac+=explicit
                    jac[:,self.geometry_indices]+=np.einsum('rcn,cng->rg',geometry[:,:,:size],geometry_jac[:,start:start+size,:])
                else:value+=np.asarray(self.kernel(z,batch,point,n))
        return value,jac,counts
