"""Single-pullback x-outer DIS with current, sparsely selected momentum panels.

This is an opt-in quadrature representation. Discrete AD differentiates the
quadrature itself. The Leibniz rule differentiates the physical integral: its
fixed physical support has a volume derivative and the moving Wo=Wcut jump
has an explicit surface term. Artificial PDF/spline partition fluxes cancel;
the PDF queries, spline coefficients/knots and nuclear probabilities stay live.
The staged x-outer and p-outer folds are independent numerical references.
"""
from dataclasses import dataclass,asdict
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.assets.grv98 import prepare
from genie_diff_scanner.models import nuclear_c12,dis_em,inelastic_bound as b
from genie_diff_scanner.models.inelastic_common import mass
from genie_diff_scanner.observables import angular_c12 as angular,inelastic_c12 as f
from genie_diff_scanner.observables.dis_x_c12 import (Rules as StagedRules,mass_squared,
    momentum_from_mass_squared,cosine_roots,x_boundaries,supported)
from genie_diff_scanner.observables.shared_c12 import SharedParameters
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


@dataclass(frozen=True)
class Rules(StagedRules):
    derivative: str = 'discrete'
    momentum_coordinate: str = 'linear'
    def __post_init__(self):
        # A one-node inner rule is an explicit experimental midpoint rule on
        # each native 1 MeV bin. It needs the same independent gradient gates.
        if min(self.x,self.phi)<2 or self.momentum<1 or min(self.join_stride,self.histogram_stride,self.uniform_x)<1:
            raise ValueError('Invalid fused DIS-x quadrature rule')
        if self.derivative not in ('discrete','leibniz'):raise ValueError('Unknown DIS derivative rule')
        if self.momentum_coordinate not in ('linear','log'):raise ValueError('Unknown DIS momentum coordinate')


@dataclass
class Topology:
    intervals: object
    x_index: object
    endpoints: object
    panels: int


class EndpointMap(NamedTuple):
    """Fixed histogram indices plus shared live (x-node, endpoint) pairs."""
    lookup: object
    feature_x: object
    feature_ids: object


class FusedDisXFold:
    component='dis'

    def __init__(self,model,bound,rule=Rules(),shared_factory=None,chunk=8192,*,compact_endpoints=False,contraction='x'):
        if not isinstance(rule,Rules):rule=Rules(**asdict(rule))
        for control in bound.controls:
            if control.canonical.startswith('inelastic.nuclear.') and control.canonical!='inelastic.nuclear.r0':
                raise NotImplementedError('Fused DIS fixed-support preparation does not implement '+control.canonical)
            if control.canonical.startswith('inelastic.common.') and control.canonical!='inelastic.common.wcut':
                raise NotImplementedError('Fused DIS physical-domain derivatives do not implement '+control.canonical)
        self.model,self.bound,self.rule=model,bound,rule
        self.xr=gauss_legendre(rule.x)
        # The experimental midpoint is local to this representation; other
        # numerical consumers keep their existing minimum-order contract.
        from genie_diff_scanner.numerics.moving_boundary import Rule
        self.pr=Rule(jnp.array([.5]),jnp.array([1.])) if rule.momentum==1 else gauss_legendre(rule.momentum)
        angular_rule=f.rules(2,rule.x,rule.phi,rule.normalization)
        self.shared_factory=shared_factory or SharedParameters(bound,angular_rule.normalization)
        self.chunk=chunk
        self.compact_endpoints=compact_endpoints
        if contraction not in ('x','w'):raise ValueError('Unknown DIS contraction')
        self.contraction=contraction
        n=bound.fixed.inelastic.nuclear
        peak=n.density_a*np.sqrt(max(0.,1-1/n.density_alpha))
        top=float(nuclear_c12.fermi_momentum(n,peak))+.002
        self.pgrid=jnp.arange(1,int(np.ceil(top*1000))+1,dtype=jnp.float64)/1000
        pdf=prepare(model.pdf)
        self.cut_index=next((i for i,c in enumerate(bound.controls) if c.canonical=='inelastic.common.wcut'),None)

        def edges(z,point,n):
            return x_boundaries(model.pdf,bound.unpack(z).inelastic,point,n,self.pgrid,rule)
        def x_nodes(z,point,n,intervals):
            edge=edges(z,point,n);lo=edge[intervals];width=edge[intervals+1]-lo
            return ((lo[:,None]+width[:,None]*self.xr.nodes).ravel(),
                    (width[:,None]*self.xr.weights).ravel())
        def unordered(p,point,x,n,join):
            q2=b.lab_kinematics(p.common,*point)[4];pdg=mass(p.common,n)
            dd=q2*(1/x-1);floor=p.common.neutron_mass+p.common.charged_pion_mass
            wo=jnp.r_[floor+.001,p.common.wcut,join.x]
            wanted=pdg*dd[:,None]/(wo[None,:]**2-pdg*pdg)
            roots=momentum_from_mass_squared(p,wanted*wanted,n)
            physical=momentum_from_mass_squared(p,floor*floor-dd,n)
            cos=cosine_roots(p,point,x,n)
            raw=jnp.concatenate([jnp.broadcast_to(self.pgrid,(len(x),len(self.pgrid))),roots,physical[:,None],cos],axis=1)
            return jnp.clip(raw,self.pgrid[0],self.pgrid[-1])
        def topology_data(z,point,n,intervals,shared):
            p=bound.unpack(z).inelastic;x,xw=x_nodes(z,point,n,intervals)
            raw=unordered(p,point,x,n,shared.joins[int(n)])
            order=jnp.argsort(raw,axis=1,stable=True);edge=jnp.take_along_axis(raw,order,axis=1)
            mid=(edge[:,1:]+edge[:,:-1])/2
            bins=jnp.clip(jnp.floor(mid*1000).astype(int)-1,0,len(shared.weights)-1)
            active=(jnp.diff(edge,axis=1)>1e-15)&(shared.weights[bins]>0)&(xw[:,None]>0)
            active&=supported(p,point,x[:,None],mid,n)
            return active,order
        def selected(p,point,x,n,join,xi,ids):
            # Rebuild only the two selected endpoints of each inner panel.
            # Ordering and support decisions came from this exact vector.
            if isinstance(ids,EndpointMap):
                features=selected(p,point,x,n,join,ids.feature_x,ids.feature_ids[:,None]).ravel()
                return jnp.concatenate([self.pgrid,features])[ids.lookup]
            q2=b.lab_kinematics(p.common,*point)[4];pdg=mass(p.common,n)
            floor=p.common.neutron_mass+p.common.charged_pion_mass
            wo=jnp.r_[floor+.001,p.common.wcut,join.x];length=len(self.pgrid)
            dd=q2*(1/x[xi,None]-1)
            wanted=pdg*dd/(wo[jnp.clip(ids-length,0,len(wo)-1)]**2-pdg*pdg)
            join_roots=momentum_from_mass_squared(p,wanted*wanted,n)
            physical=momentum_from_mass_squared(p,floor*floor-dd,n)
            cos=cosine_roots(p,point,x,n)
            cos_id=jnp.clip(ids-length-len(wo)-1,0,3)
            result=jnp.where(ids<length,self.pgrid[jnp.minimum(ids,length-1)],
                   jnp.where(ids<length+len(wo),join_roots,
                   jnp.where(ids==length+len(wo),physical,cos[xi[:,None],cos_id])))
            return jnp.clip(result,self.pgrid[0],self.pgrid[-1])
        def kernel(z,point,n,intervals,xi,ids,shared):
            p=bound.unpack(z).inelastic
            # In the continuous derivative, these are numerical partition
            # boundaries of a physically FIXED (x,p) support. Their fluxes
            # cancel. The true moving Wo=Wcut jump is integrated separately.
            geometry_z=jax.lax.stop_gradient(z) if rule.derivative=='leibniz' else z
            geometry_p=bound.unpack(geometry_z).inelastic
            x,xw=x_nodes(geometry_z,point,n,intervals)
            q2=b.lab_kinematics(p.common,*point)[4];join=shared.joins[int(n)]
            # Exactly one structure-function evaluation per outer x node.
            structure=jax.vmap(lambda xx:jnp.asarray(dis_em.structure_functions(pdf,p.dis,p.common,xx,q2,n)))(x)
            if contraction=='x':structure*=b.nuclear_factor(p.nuclear_dis,x)[:,None]
            geometry_join=jax.tree.map(jax.lax.stop_gradient,join) if rule.derivative=='leibniz' else join
            endpoints=selected(geometry_p,point,x,n,geometry_join,xi,ids)
            low=endpoints[:,0];width=endpoints[:,1]-low
            if rule.momentum_coordinate=='log':
                # The angular/boost measure contains 1/p. Integrating in log p
                # cancels it, while retaining every native p-bin boundary and
                # the exact dp=p*d(log p) Jacobian. No density is replaced.
                logwidth=jnp.log1p(width/low)
                pn=low[:,None]*jnp.exp(logwidth[:,None]*self.pr.nodes)
                pw=logwidth[:,None]*pn*self.pr.weights
            else:
                pn=low[:,None]+width[:,None]*self.pr.nodes
                pw=width[:,None]*self.pr.weights
            index=jnp.clip(jnp.floor(pn*1000).astype(int)-1,0,len(shared.weights)-1)
            if contraction=='x':
                # The exact dp/p measure cancels the log-coordinate p factor.
                pw_over_p=logwidth[:,None]*self.pr.weights if rule.momentum_coordinate=='log' else pw/pn
                weight=pw_over_p*1000*shared.weights[index]*xw[xi,None]/x[xi,None]
                xx=jnp.broadcast_to(x[xi,None],pn.shape)
                sf=jnp.broadcast_to(structure[xi,None,:],pn.shape+(3,))
                values=jax.vmap(lambda pp,xxx,ss:angular.dis_x_moment(p,point,pp,xxx,n,angular_rule,join,ss))(
                    pn.ravel(),xx.ravel(),sf.reshape((-1,3))).reshape(pn.shape)
                c=p.common;d=p.dis;_,kf,_,q3,_,_=b.lab_kinematics(c,*point)
                from genie_diff_scanner.models.tensor_em import GEV2_TO_NB
                factor=3*c.alpha**2*jnp.pi*kf*d.scale*GEV2_TO_NB/(2*jnp.sin(d.weinberg_angle)**4*mass(c,n)*q2*q2*q3)
                return factor*jnp.sum(jnp.where(weight!=0,weight*values,0.))
            weight=pw*1000*shared.weights[index]*xw[xi,None]
            xx=x[xi,None];w=jnp.sqrt(mass_squared(p,pn,n)+q2*(1/xx-1))
            sf=jnp.broadcast_to(structure[xi,None,:],pn.shape+(3,))
            def at(pp,ww,ss):
                return angular.dis_node_from_structure(p,point,pp,ww,n,angular_rule,join,ss,certified=True)
            values=jax.vmap(at)(pn.ravel(),w.ravel(),sf.reshape((-1,3))).reshape(pn.shape)
            return jnp.sum(jnp.where(weight!=0,weight*values*q2/(2*w*xx*xx),0.))
        def atom(z,point,n,shared):
            p=bound.unpack(z).inelastic
            return shared.atom*b.state(model.pdf,p,p.nuclear,p.nuclear_dis,*point,jnp.zeros(3),n,shared.norms,shared.joins[int(n)])[1]
        self.edges=jax.jit(edges,static_argnums=2)
        self.topology_data=jax.jit(topology_data,static_argnums=2)
        self.kernel=jax.jit(kernel,static_argnums=2)
        self.kernel_vg=jax.jit(jax.value_and_grad(kernel,argnums=(0,6)),static_argnums=2)
        self.atom=jax.jit(atom,static_argnums=2)
        self.atom_vg=jax.jit(jax.value_and_grad(atom,argnums=(0,3)),static_argnums=2)
        flux_rule=gauss_legendre(max(4,rule.momentum))
        def flux_edges(z,point,n):
            p=bound.unpack(z).inelastic;c=p.common;pdg=mass(c,n)
            delta=(c.wcut*c.wcut-pdg*pdg)/pdg
            edges=f.momentum_boundaries(model.pdf,p,*point,n,None,
                     coefficients=(jnp.array([1.]),jnp.array([delta]),jnp.array([0.])))
            floor=c.neutron_mass+c.charged_pion_mass
            wanted=2*floor*floor/(jnp.sqrt(delta*delta+4*floor*floor)+delta)
            physical=momentum_from_mass_squared(p,wanted*wanted,n)
            return jnp.sort(jnp.clip(jnp.r_[edges,physical],self.pgrid[0],self.pgrid[-1]))
        def flux_active(z,point,n,shared):
            p=bound.unpack(z).inelastic;c=p.common;pdg=mass(c,n)
            edge=flux_edges(z,point,n);pn=(edge[1:]+edge[:-1])/2
            en=nuclear_c12.bound_energy(p.nuclear,pn,n);m=jnp.sqrt(en*en-pn*pn)
            w2=m*m+m/pdg*(c.wcut*c.wcut-pdg*pdg)
            _,_,q0,q3,q2,_=b.lab_kinematics(c,*point)
            t=(m*m+2*en*q0-q2-w2)/(2*pn*q3)
            index=jnp.clip(jnp.floor(pn*1000).astype(int)-1,0,len(shared.weights)-1)
            floor=c.neutron_mass+c.charged_pion_mass
            keep=(jnp.diff(edge)>1e-15)&(abs(t)<1)&(w2>=floor*floor)&(shared.weights[index]>0)&(c.wcut>floor+.001)
            return keep
        def flux(z,point,n,indices,mask,shared):
            p=bound.unpack(z).inelastic;c=p.common;pdg=mass(c,n)
            edge=flux_edges(z,point,n);lo=edge[indices];width=(edge[indices+1]-lo)*mask
            pn=(lo[:,None]+width[:,None]*flux_rule.nodes).ravel()
            en=nuclear_c12.bound_energy(p.nuclear,pn,n);m=jnp.sqrt(en*en-pn*pn)
            w=jnp.sqrt(m*m+m/pdg*(c.wcut*c.wcut-pdg*pdg))
            q2=b.lab_kinematics(c,*point)[4];x=q2/(w*w-m*m+q2)
            # Disable only the outer suppression when evaluating its jump.
            # Cut-dependent spline values still supply the actual jump below.
            bare=p._replace(common=c._replace(wcut=-1.))
            sf=jax.vmap(lambda xx:jnp.asarray(dis_em.structure_functions(pdf,p.dis,c,xx,q2,n)))(x)
            values=jax.vmap(lambda pp,ww,ss:angular.dis_node_from_structure(bare,point,pp,ww,n,angular_rule,shared.joins[int(n)],ss,certified=True))(pn,w,sf)
            from genie_diff_scanner.models.dis_join import evaluate
            jump=p.dis.nrb_scale*evaluate(shared.joins[int(n)],c.wcut)-1
            index=jnp.clip(jnp.floor(pn*1000).astype(int)-1,0,len(shared.weights)-1)
            weight=(width[:,None]*flux_rule.weights).ravel()*1000*shared.weights[index]
            # dW_physical/dWcut along Wo=Wcut, at fixed p.
            return jnp.sum(weight*values*m*c.wcut/(pdg*w))*jump
        self.flux_active=jax.jit(flux_active,static_argnums=2)
        self.flux=jax.jit(flux,static_argnums=2)

    def topology(self,z,point,n,shared):
        edge=np.asarray(self.edges(z,point,n));ids=np.flatnonzero(np.diff(edge)>1e-15)
        if not len(ids):return None
        capacity=2**int(np.ceil(np.log2(len(ids))))
        # Repeat a real outer interval; padding affects only the shape and
        # never supplies additional selected inner panels.
        padded=np.pad(ids,(0,capacity-len(ids)),mode='edge')
        active,order=self.topology_data(z,point,n,jnp.asarray(padded),shared.values)
        active=np.asarray(active).copy();order=np.asarray(order);active[len(ids)*self.rule.x:]=False
        xi,pi=np.nonzero(active);size=len(xi)
        if not size:return None
        ids2=np.stack([order[xi,pi],order[xi,pi+1]],axis=1)
        capacity=self.chunk*((size+self.chunk-1)//self.chunk)
        # Coincident endpoints make padded panels exactly zero at every vector.
        xi=np.r_[xi,np.full(capacity-size,xi[0])]
        ids2=np.r_[ids2,np.full((capacity-size,2),ids2[0,0])]
        if self.compact_endpoints:
            # Histogram edges are fixed. Only distinct moving roots need the
            # nonlinear reconstruction/AD; repeated uses gather their values
            # and sum their cotangents. These identities are rebuilt at z.
            length=len(self.pgrid);mask=ids2>=length
            stride=length+len(shared.values.joins[int(n)].x)+7
            keys=np.broadcast_to(xi[:,None],ids2.shape)[mask]*stride+ids2[mask]
            # In sorted panels, the right endpoint of one interval and the
            # left endpoint of the next are adjacent. A linear run encoding
            # shares these uses without sorting another host-side key array.
            first=np.r_[True,keys[1:]!=keys[:-1]] if len(keys) else np.empty(0,dtype=bool)
            unique=keys[first];inverse=np.cumsum(first)-1
            lookup=ids2.copy();lookup[mask]=length+inverse
            if len(unique):
                capacity=2**int(np.ceil(np.log2(len(unique))))
                unique=np.pad(unique,(0,capacity-len(unique)),mode='edge')
            ids2=EndpointMap(jnp.asarray(lookup,dtype=jnp.int32),
                             jnp.asarray(unique//stride,dtype=jnp.int32),
                             jnp.asarray(unique%stride,dtype=jnp.int32))
        else:ids2=jnp.asarray(ids2)
        return Topology(jnp.asarray(padded,dtype=jnp.int32),jnp.asarray(xi,dtype=jnp.int32),ids2,size)

    def evaluate(self,z,point,gradient=True,shared=None):
        z=np.asarray(z);e,ep,co=map(float,point);c=self.bound.fixed.inelastic.common
        if not(e>=ep>c.electron_mass and abs(co)<=1):raise ValueError('Invalid kinematics')
        if float(b.lab_kinematics(c,e,ep,co)[4])<c.q2_min:return np.zeros(2),np.zeros((2,len(z))),[]
        shared=shared or self.shared_factory.prepare(z,gradient)
        if not np.array_equal(shared.z,z) or (gradient and shared.jacobian is None):raise ValueError('Stale shared parameters')
        point=jnp.asarray(point);value=0.;jac=np.zeros(len(z));counts=[]
        adjoints=[np.zeros_like(np.asarray(v)) for v in jax.tree.leaves(shared.values)]
        def add(result):
            nonlocal value,jac
            if gradient:
                v,(g,cot)=result;value+=float(v);jac+=np.asarray(g)
                for target,part in zip(adjoints,jax.tree.leaves(cot)):target+=np.asarray(part)
            else:value+=float(result)
        for n in (False,True):
            plan=self.topology(z,point,n,shared)
            add((self.atom_vg if gradient else self.atom)(z,point,n,shared.values))
            if plan is None:continue
            add((self.kernel_vg if gradient else self.kernel)(z,point,n,plan.intervals,plan.x_index,plan.endpoints,shared.values))
            counts.append(plan.panels*self.rule.momentum)
        if gradient:
            for cot,derivative in zip(adjoints,shared.jacobian):jac+=cot.ravel()@derivative.reshape((-1,len(z)))
            if self.rule.derivative=='leibniz' and self.cut_index is not None:
                for n in (False,True):
                    ids=np.flatnonzero(np.asarray(self.flux_active(z,point,n,shared.values)))
                    if not len(ids):continue
                    capacity=2**int(np.ceil(np.log2(len(ids))))
                    mask=jnp.asarray(np.arange(capacity)<len(ids));padded=jnp.asarray(np.pad(ids,(0,capacity-len(ids)),mode='edge'))
                    jac[self.cut_index]+=float(self.flux(z,point,n,padded,mask,shared.values))*self.bound.spec.free[self.cut_index].scale
        return np.array([0.,value]),np.stack([np.zeros(len(z)),jac]),counts
