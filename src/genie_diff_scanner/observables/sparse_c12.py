"""Sparse evaluation of the general moving-boundary quadrature.

Only interval indices are selected on the host. Every endpoint, node, weight,
normalization and physics coefficient is recomputed inside AD. The staged
chain rule contracts exact AD partials; it is not a response approximation.
"""
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import dis_join,nuclear_c12,res_em,inelastic_bound as b
from genie_diff_scanner.observables import inelastic_c12 as f,prepared_c12 as old,c12
from genie_diff_scanner.observables.shared_c12 import SharedParameters
from genie_diff_scanner.observables import angular_c12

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
    def __init__(self, model, bound, rule, chunk=4096, component=None, shared_factory=None, join_stride=1, derivative_mode='fused', angular_mode='factored', pdf_mode='native'):
        self.model,self.bound,self.rule,self.chunk=model,bound,rule,chunk
        if component not in (None,'res','dis'):raise ValueError('Unknown component')
        self.component=component
        if derivative_mode not in ('fused','vjp','jacobian'):raise ValueError('Unknown geometry derivative mode')
        self.derivative_mode=derivative_mode
        if angular_mode not in ('factored','legacy'):raise ValueError('Unknown angular mode')
        self.angular_mode=angular_mode
        if pdf_mode not in ('native','slice'):raise ValueError('Unknown PDF evaluation mode')
        if pdf_mode=='slice' and angular_mode!='factored':raise ValueError('PDF slice requires factored angular kernel')
        self.pdf_mode=pdf_mode
        from genie_diff_scanner.assets.grv98 import prepare as prepare_pdf
        # Fixed external vertices; the live x and PDF-floor/Q2 coordinates
        # still enter the exact native triangle interpolation inside AD.
        evaluation_grid=prepare_pdf(model.pdf) if pdf_mode=='native' and component=='dis' else model.pdf
        if pdf_mode=='slice':
            from genie_diff_scanner.assets.grv98_slice import prepare as pdf_slice
            from genie_diff_scanner.models.dis_slice import structure_functions_sliced
        self.shared_factory=shared_factory or SharedParameters(bound,rule.normalization)
        if not isinstance(join_stride,int) or join_stride<1:raise ValueError('Invalid join partition stride')
        self.geometry_indices=np.array([i for i,c in enumerate(bound.controls) if c.name in GEOMETRY],dtype=int)
        def parameter(g):
            return bound.unpack(jnp.zeros(len(bound.controls)).at[self.geometry_indices].set(g)).inelastic
        def join_x(p):
            c=p.common;x=jnp.linspace(c.neutron_mass+c.charged_pion_mass+.001,c.wcut+.1,300)
            if join_stride>1:
                # Quadrature partition only: kernels still use all 300 native
                # spline knots. Retain knots near thresholds and the cut.
                features=jnp.r_[c.neutron_mass+jnp.arange(2,18)*c.charged_pion_mass,c.wcut]
                near=jnp.clip(jnp.searchsorted(x,features)[:,None]+jnp.arange(-2,3),0,299).ravel()
                x=x[jnp.r_[jnp.arange(0,300,join_stride),299,near]]
            return dis_join.Spline(x,jnp.zeros_like(x),jnp.zeros_like(x))
        def momentum(g,point,n):
            p=parameter(g);return f.momentum_boundaries(model.pdf,p,*point,n,join_x(p),component)
        def momentum_data(g,point,n,indices,probabilities=None):
            p=parameter(g);edges=momentum(g,point,n);i=indices//len(rule.momentum.nodes);j=indices%len(rule.momentum.nodes)
            pn=edges[i]+(edges[i+1]-edges[i])*rule.momentum.nodes[j]
            weights=nuclear_c12.momentum_weights(p.nuclear)[0] if probabilities is None else probabilities
            index=jnp.clip(jnp.floor(pn*1000).astype(int)-1,0,len(weights)-1)
            pw=(edges[i+1]-edges[i])*rule.momentum.weights[j]*1000*weights[index]
            en=nuclear_c12.bound_energy(p.nuclear,pn,n);m=jnp.sqrt(en*en-pn*pn)
            _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point)
            center=m*m+2*en*q0-q2;spread=2*pn*q3
            lo=jnp.maximum(p.common.neutron_mass+2e-6,jnp.sqrt(jnp.maximum(center-spread,1e-30)))
            hi=jnp.maximum(lo,jnp.sqrt(jnp.maximum(center+spread,1e-30)))
            return pn,pw,m,lo,hi
        def unordered_edges(g,point,n,indices,probabilities=None):
            pn,pw,m,lo,hi=momentum_data(g,point,n,indices,probabilities)
            p=parameter(g);q2=b.lab_kinematics(p.common,*point)[4]
            aa,bb,dd=f._boundary_coefficients(model.pdf,p,q2,n,join_x(p),component)
            roots=jnp.sqrt(jnp.maximum(aa[None,:]*m[:,None]**2+bb[None,:]*m[:,None]+dd[None,:],1e-30))
            # Preserve the original clip on the explicit endpoints as well:
            # its tie derivatives contribute at closed/zero-width panels.
            edges=jnp.clip(jnp.concatenate([lo[:,None],hi[:,None],roots],axis=1),lo[:,None],hi[:,None])
            return pn,pw,edges
        def geometry_base(g,point,n,indices,probabilities=None):
            pn,pw,edges=unordered_edges(g,point,n,indices,probabilities)
            return pn,pw,jnp.sort(edges,axis=1)
        def ordered_edges(g,point,n,indices):
            _,_,edges=unordered_edges(g,point,n,indices)
            order=jnp.argsort(edges,axis=1,stable=True)
            return jnp.take_along_axis(edges,order,axis=1),order
        def plan_data(g,point,n,indices):
            pn,_,raw=unordered_edges(g,point,n,indices)
            order=jnp.argsort(raw,axis=1,stable=True)
            edges=jnp.take_along_axis(raw,order,axis=1)
            keep=jnp.ones((len(indices),edges.shape[1]-1),dtype=bool)
            if component=='dis':
                p=parameter(g);c=p.common
                en=nuclear_c12.bound_energy(p.nuclear,pn,n);m=jnp.sqrt(en*en-pn*pn)
                pdg=c.neutron_mass if n else c.proton_mass
                floor=c.neutron_mass+c.charged_pion_mass
                outer=jnp.sqrt(jnp.maximum(m*m+m/pdg*((floor+.001)**2-pdg*pdg),0.))
                lower=jnp.maximum(floor,outer)
                # Only discard intervals wholly below a physical threshold.
                # Keep floating-point neighbors of the boundary conservatively;
                # the retained endpoints and all their derivatives stay live.
                margin=64*jnp.finfo(jnp.float64).eps*(1+lower)
                keep=edges[:,1:]>=lower[:,None]-margin[:,None]
            return edges,order,keep
        def geometry(g,point,n,indices,pi,wi,probabilities=None):
            if wi.ndim==2:
                # Current topology carries original endpoint identities. Only
                # these endpoints are rebuilt in AD; no sort or dense W mesh
                # is needed. This is the same stable permutation as the
                # reference sort, including coincident-boundary ties.
                pn,pw,m,low,high=momentum_data(g,point,n,indices,probabilities)
                p=parameter(g);q2=b.lab_kinematics(p.common,*point)[4]
                aa,bb,dd=f._boundary_coefficients(model.pdf,p,q2,n,join_x(p),component)
                k=jnp.maximum(wi-2,0);mm=m[pi,None]
                roots=jnp.sqrt(jnp.maximum(aa[k]*mm*mm+bb[k]*mm+dd[k],1e-30))
                endpoints=jnp.where(wi==0,low[pi,None],jnp.where(wi==1,high[pi,None],roots))
                endpoints=jnp.clip(endpoints,low[pi,None],high[pi,None])
                lo=endpoints[:,0];width=endpoints[:,1]-lo
            else:
                # Retain the dense sorted path for independent checks and
                # external callers using interval ranks.
                pn,pw,edges=geometry_base(g,point,n,indices,probabilities)
                lo=edges[pi,wi];width=edges[pi,wi+1]-lo
            w=lo[:,None]+width[:,None]*rule.w.nodes
            weight=pw[pi,None]*width[:,None]*rule.w.weights
            return jnp.stack([jnp.broadcast_to(pn[pi,None],w.shape).ravel(),w.ravel(),weight.ravel()])
        def kernel(z,nodes,point,n,shared):
            p=bound.unpack(z).inelastic;c=p.common;r=p.res;d=p.dis
            norms=shared.norms;join=shared.joins[int(n)]
            q2=b.lab_kinematics(c,*point)[4]
            sliced=pdf_slice(model.pdf,jnp.maximum(q2,d.pdf_q2_min)) if pdf_mode=='slice' and component=='dis' else None
            basis=jnp.array([r.omega,1.,1/r.omega,1/r.omega**2])*r.scale/(1+q2/r.mv**2)**4
            def at(pn,w,weight):
                if component=='dis':
                    if sliced is not None:
                        en=nuclear_c12.bound_energy(p.nuclear,pn,n);m2=en*en-pn*pn
                        x=jnp.clip(q2/(w*w-m2+q2),0.,1.)
                        structure=structure_functions_sliced(sliced,d,c,x,q2,n)
                        node=angular_c12.dis_node_from_structure(p,point,pn,w,n,rule,join,structure,certified=True)
                    else:node=angular_c12.dis_node(evaluation_grid,p,point,pn,w,n,rule,join,certified=True) if angular_mode=='factored' else dis_node(evaluation_grid,p,point,pn,w,n,rule,join)
                    return weight*node
                if component=='res' and angular_mode=='factored':
                    res,positive=angular_c12.res_value(p,point,pn,w,n,rule,norms)
                    rr=jnp.where(w<c.wcut,res,0.)
                    return jnp.where(weight==0,0.,jnp.where(positive,weight*rr,jnp.nan))
                res,wo,dis,positive=old.node(model.pdf,p,*point,pn,w,n,rule,norms)
                rr=jnp.where(w<c.wcut,jnp.dot(res,basis),0.)
                dd=dis*d.scale*jnp.where(wo<c.wcut,d.nrb_scale*dis_join.evaluate(join,wo),1.)
                if component=='res':return jnp.where(weight==0,0.,jnp.where(positive,weight*rr,jnp.nan))
                elif component=='dis':rr=jnp.asarray(0.);positive=True
                return jnp.where(weight==0,0.,jnp.where(positive,weight*jnp.stack([rr,dd]),jnp.nan))
            return jnp.sum(jax.vmap(at)(*nodes),axis=0)
        def atom(z,point,n,shared):
            p=bound.unpack(z).inelastic;weight=shared.atom
            norms=shared.norms;join=shared.joins[int(n)]
            result=weight*b.state(model.pdf,p,p.nuclear,p.nuclear_dis,*point,jnp.zeros(3),n,norms,join)
            if component=='res':return result[0]
            elif component=='dis':return result[1]
            return result
        self.momentum=jax.jit(momentum,static_argnums=2)
        self.base=jax.jit(geometry_base,static_argnums=2)
        self.ordered_edges=jax.jit(ordered_edges,static_argnums=2)
        self.plan_data=jax.jit(plan_data,static_argnums=2)
        self.geometry=jax.jit(geometry,static_argnums=2)
        self.geometry_jac=jax.jit(jax.jacfwd(geometry),static_argnums=2)
        def geometry_vjp(g,point,n,indices,pi,wi,cotangent):
            _,pullback=jax.vjp(lambda gg:geometry(gg,point,n,indices,pi,wi),g)
            return pullback(cotangent)[0]
        self.geometry_vjp=jax.jit(geometry_vjp,static_argnums=2)
        def fused(z,g,point,n,indices,pi,wi,shared):
            return kernel(z,geometry(g,point,n,indices,pi,wi,shared.weights),point,n,shared)
        self.fused=jax.jit(fused,static_argnums=3)
        self.fused_jac=jax.jit(jax.jacrev(fused,argnums=(0,1,7)),static_argnums=3)
        if component is not None:self.fused_vg=jax.jit(jax.value_and_grad(fused,argnums=(0,1,7)),static_argnums=3)
        self.kernel=jax.jit(kernel,static_argnums=3)
        self.kernel_jac=jax.jit(jax.jacrev(kernel,argnums=(0,1,4)),static_argnums=3)
        if component is not None:self.kernel_vg=jax.jit(jax.value_and_grad(kernel,argnums=(0,1,4)),static_argnums=3)
        self.atom=jax.jit(atom,static_argnums=2)
        self.atom_jac=jax.jit(jax.jacrev(atom,argnums=(0,3)),static_argnums=2)
        if component is not None:self.atom_vg=jax.jit(jax.value_and_grad(atom,argnums=(0,3)),static_argnums=2)
        # Batched callers keep the full moving-geometry and shared-quantity
        # chain rule inside one compiled dispatch. vmap of scalar pullbacks
        # avoids a cross-point Jacobian with identically zero off-diagonals.
        if component is not None:
            def complete(z,point,n,indices,pi,wi,shared):
                return atom(z,point,n,shared)+fused(z,z[self.geometry_indices],point,n,indices,pi,wi,shared)
            def complete_vg(z,point,n,indices,pi,wi,shared,derivatives):
                value,(gradient,cotangent)=jax.value_and_grad(complete,argnums=(0,6))(z,point,n,indices,pi,wi,shared)
                for cot,derivative in zip(jax.tree.leaves(cotangent),derivatives):
                    gradient+=cot.reshape(-1)@derivative.reshape((-1,len(z)))
                return value,gradient
            def atom_complete_vg(z,point,n,shared,derivatives):
                value,(gradient,cotangent)=jax.value_and_grad(atom,argnums=(0,3))(z,point,n,shared)
                for cot,derivative in zip(jax.tree.leaves(cotangent),derivatives):
                    gradient+=cot.reshape(-1)@derivative.reshape((-1,len(z)))
                return value,gradient
            self.batch_complete=jax.jit(jax.vmap(complete,in_axes=(None,0,None,0,0,0,None)),static_argnums=2)
            self.batch_complete_vg=jax.jit(jax.vmap(complete_vg,in_axes=(None,0,None,0,0,0,None,None)),static_argnums=2)
            self.batch_atom=jax.jit(jax.vmap(atom,in_axes=(None,0,None,None)),static_argnums=2)
            self.batch_atom_vg=jax.jit(jax.vmap(atom_complete_vg,in_axes=(None,0,None,None,None)),static_argnums=2)
            self.batch_momentum=jax.jit(jax.vmap(momentum,in_axes=(None,0,None)),static_argnums=2)
            self.batch_base=jax.jit(jax.vmap(geometry_base,in_axes=(None,0,None,0)),static_argnums=2)
            self.batch_ordered_edges=jax.jit(jax.vmap(ordered_edges,in_axes=(None,0,None,0)),static_argnums=2)
            self.batch_plan_data=jax.jit(jax.vmap(plan_data,in_axes=(None,0,None,0)),static_argnums=2)

    def topology(self,z,point,n,weights=None):
        g=jnp.asarray(z)[self.geometry_indices];edges=np.asarray(self.momentum(g,point,n))
        if weights is None:weights=np.asarray(self.shared_factory.weights(z))
        mid=(edges[1:]+edges[:-1])/2;index=np.clip(np.floor(mid*1000).astype(int)-1,0,len(weights)-1)
        bins=np.flatnonzero((np.diff(edges)>1e-15)&(mid>=.001)&(weights[index]>0))
        ids=(bins[:,None]*len(self.rule.momentum.nodes)+np.arange(len(self.rule.momentum.nodes))).ravel()
        if not len(ids):return None
        # A small power-of-two family prevents recompilation for each point.
        capacity=2**int(np.ceil(np.log2(len(ids))))
        padded=np.pad(ids,(0,capacity-len(ids)),mode='edge')
        wedges,order,keep=self.plan_data(g,point,n,padded);order=np.asarray(order)
        width=np.diff(np.asarray(wedges),axis=1)
        width[len(ids):]=0
        pi,wi=np.nonzero((width>1e-15)&np.asarray(keep));size=len(pi)
        if not size:return None
        block=max(1,self.chunk//len(self.rule.w.nodes))
        capacity=block*((size+block-1)//block)
        # Repeating a zero-width interval makes harmless padded geometry.
        zero=np.argwhere(width[:len(ids)]==0)[0]
        pi=np.r_[pi,np.full(capacity-size,zero[0])];wi=np.r_[wi,np.full(capacity-size,zero[1])]
        endpoints=np.stack([order[pi,wi],order[pi,wi+1]],axis=1)
        return Topology(jnp.asarray(padded),jnp.asarray(pi),jnp.asarray(endpoints),size)

    def evaluate(self,z,point,gradient=True,shared=None):
        """Two components and a fully chained Jacobian in scaled coordinates.

        Unchecked quadrature: the caller must validate parameters and apply a
        refinement test before accepting predictions or derivatives.
        """
        e,ep,co=map(float,point);c=self.bound.fixed.inelastic.common
        if not (e>=ep>c.electron_mass and abs(co)<=1):raise ValueError('Invalid kinematics')
        ki=np.sqrt(e*e-c.electron_mass**2);kf=np.sqrt(ep*ep-c.electron_mass**2)
        q2=2*(e*ep-ki*kf*co-c.electron_mass**2)
        if q2<c.q2_min:return np.zeros(2),np.zeros((2,len(z))),[]
        shared=shared or self.shared_factory.prepare(z,gradient)
        if not np.array_equal(shared.z,z) or (gradient and shared.jacobian is None):
            raise ValueError('Shared quantities must match current parameters and derivative request')
        adjoints=[np.zeros((2,)+x.shape) for x in jax.tree.leaves(shared.values)]
        channel=0 if self.component=='res' else 1
        def accumulate(cot):
            for target,leaf in zip(adjoints,jax.tree.leaves(cot)):
                if self.component is None:target+=np.asarray(leaf)
                else:target[channel]+=np.asarray(leaf)
        z=jnp.asarray(z);point=jnp.asarray(point);value=np.zeros(2);jac=np.zeros((2,len(z)))
        g=z[self.geometry_indices]
        counts=[]
        for n in (False,True):
            plan=self.topology(z,point,n,shared.weights)
            if self.component is not None:
                if gradient:
                    av,(ag,ac)=self.atom_vg(z,point,n,shared.values)
                    jac[channel]+=np.asarray(ag);accumulate(ac)
                else:av=self.atom(z,point,n,shared.values)
                value[channel]+=float(av)
            else:
                value+=np.asarray(self.atom(z,point,n,shared.values))
                if gradient:
                    ag,ac=self.atom_jac(z,point,n,shared.values);jac+=np.asarray(ag);accumulate(ac)
            if plan is None:continue
            if self.derivative_mode=='fused':
                inputs=(z,g,point,n,plan.momentum_indices,plan.panel_p,plan.panel_w,shared.values)
                counts.append(plan.active_panels*len(self.rule.w.nodes))
                if self.component is not None:
                    if gradient:
                        val,(explicit,geometric,cot)=self.fused_vg(*inputs)
                        jac[channel]+=np.asarray(explicit);jac[channel,self.geometry_indices]+=np.asarray(geometric);accumulate(cot)
                    else:val=self.fused(*inputs)
                    value[channel]+=float(val)
                else:
                    value+=np.asarray(self.fused(*inputs))
                    if gradient:
                        explicit,geometric,cot=self.fused_jac(*inputs)
                        jac+=np.asarray(explicit);jac[:,self.geometry_indices]+=np.asarray(geometric);accumulate(cot)
                continue
            args=(g,point,n,plan.momentum_indices,plan.panel_p,plan.panel_w)
            nodes=self.geometry(*args);counts.append(plan.active_panels*len(self.rule.w.nodes))
            geometry_jac=np.asarray(self.geometry_jac(*args)) if gradient and self.derivative_mode=='jacobian' else None
            cotangents=[]
            for start in range(0,nodes.shape[1],self.chunk):
                size=min(self.chunk,nodes.shape[1]-start)
                batch=jnp.pad(nodes[:,start:start+size],((0,0),(0,self.chunk-size)),mode='edge')
                batch=batch.at[2,size:].set(0.)
                if self.component is not None:
                    if gradient:
                        val,(explicit,geometry,cot)=self.kernel_vg(z,batch,point,n,shared.values)
                        accumulate(cot)
                        jac[channel]+=np.asarray(explicit)
                        if self.derivative_mode=='vjp':cotangents.append(geometry[:,:size])
                        else:jac[channel,self.geometry_indices]+=np.einsum('cn,cng->g',np.asarray(geometry)[:,:size],geometry_jac[:,start:start+size,:])
                    else:val=self.kernel(z,batch,point,n,shared.values)
                    value[channel]+=float(val)
                elif gradient:
                    value+=np.asarray(self.kernel(z,batch,point,n,shared.values))
                    explicit,geometry,cot=self.kernel_jac(z,batch,point,n,shared.values)
                    jac+=np.asarray(explicit);accumulate(cot)
                    if self.derivative_mode=='vjp':cotangents.append(geometry[:,:,:size])
                    else:jac[:,self.geometry_indices]+=np.einsum('rcn,cng->rg',np.asarray(geometry)[:,:,:size],geometry_jac[:,start:start+size,:])
                else:value+=np.asarray(self.kernel(z,batch,point,n,shared.values))
            if gradient and self.derivative_mode=='vjp':
                cotangent=jnp.concatenate(cotangents,axis=-1)
                if self.component is not None:jac[channel,self.geometry_indices]+=np.asarray(self.geometry_vjp(*args,cotangent))
                else:
                    for channel_index in range(2):jac[channel_index,self.geometry_indices]+=np.asarray(self.geometry_vjp(*args,cotangent[channel_index]))
        if gradient:
            for cot,derivative in zip(adjoints,shared.jacobian):
                jac+=cot.reshape((2,-1))@derivative.reshape((-1,len(z)))
        return value,jac,counts
