"""Current-topology batching of direct component folds.

Only integer panel selections are grouped on the host. Coordinates, measures,
atoms and every shared/geometry derivative are evaluated at the current vector.
Exact-capacity buckets avoid introducing extra nuclear quadrature padding.
"""
from collections import defaultdict
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.observables.sparse_c12 import Topology


class BatchedFold:
    def __init__(self,fold,batch_size=4):
        if fold.component not in ('res','dis') or fold.derivative_mode!='fused':
            raise ValueError('BatchedFold requires a scalar fused RES/DIS fold')
        if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Positive integer batch size required')
        self.fold,self.batch_size=fold,batch_size
        self.component,self.shared_factory=fold.component,fold.shared_factory

    def evaluate(self,z,point,gradient=True,shared=None):
        v,g,counts=self.evaluate_many(z,np.asarray(point)[None,:],gradient,shared=shared)
        return v[0],g[0],counts[0]

    def _topologies(self,z,points,neutron,weights):
        fold=self.fold;g=jnp.asarray(z)[fold.geometry_indices];result={};groups=defaultdict(list)
        momentum_order=len(fold.rule.momentum.nodes)
        # Bound temporary geometry arrays and compile a small family of point
        # batch lengths. No topology/mask is reused across parameter vectors.
        for start in range(0,len(points),self.batch_size):
            chunk=points[start:start+self.batch_size]
            rows=np.asarray(fold.batch_momentum(g,chunk,neutron))
            for offset,edges in enumerate(rows):
                i=start+offset;mid=(edges[1:]+edges[:-1])/2
                bins=np.clip(np.floor(mid*1000).astype(int)-1,0,len(weights)-1)
                active=np.flatnonzero((np.diff(edges)>1e-15)&(mid>=.001)&(weights[bins]>0))
                ids=(active[:,None]*momentum_order+np.arange(momentum_order)).ravel()
                if not len(ids):result[i]=None;continue
                capacity=2**int(np.ceil(np.log2(len(ids))))
                padded=np.pad(ids,(0,capacity-len(ids)),mode='edge')
                groups[capacity].append((i,padded,len(ids)))
        for group in groups.values():
            for start in range(0,len(group),self.batch_size):
                batch=group[start:start+self.batch_size];indices=[r[0] for r in batch]
                padded=np.stack([r[1] for r in batch])
                wedges,orders,keeps=fold.batch_plan_data(g,points[indices],neutron,padded)
                widths=np.diff(np.asarray(wedges),axis=-1)
                for (i,ids,size),width,order,keep in zip(batch,widths,np.asarray(orders),np.asarray(keeps)):
                    width[size:]=0
                    pi,wi=np.nonzero((width>1e-15)&keep);active=len(pi)
                    if not active:result[i]=None;continue
                    block=max(1,fold.chunk//len(fold.rule.w.nodes));capacity=block*((active+block-1)//block)
                    zero=np.argwhere(width[:size]==0)[0]
                    pi=np.r_[pi,np.full(capacity-active,zero[0])]
                    wi=np.r_[wi,np.full(capacity-active,zero[1])]
                    endpoints=np.stack([order[pi,wi],order[pi,wi+1]],axis=1)
                    result[i]=Topology(jnp.asarray(ids),jnp.asarray(pi),jnp.asarray(endpoints),active)
        return result

    def evaluate_many(self,z,points,gradient=True,shared=None):
        points=np.asarray(points,dtype=float);z=np.asarray(z,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError('Expected finite N by 3 points')
        c=self.fold.bound.fixed.inelastic.common;e,ep,co=points.T
        if not np.all((e>=ep)&(ep>c.electron_mass)&(abs(co)<=1)):raise ValueError('Invalid kinematics')
        ki=np.sqrt(e*e-c.electron_mass**2);kf=np.sqrt(ep*ep-c.electron_mass**2)
        active=np.flatnonzero(2*(e*ep-ki*kf*co-c.electron_mass**2)>=c.q2_min)
        values=np.zeros((len(points),2));jac=np.zeros((len(points),2,len(z)));counts=[[] for _ in points]
        if not len(active):return values,jac,counts
        shared=shared or self.shared_factory.prepare(z,gradient)
        if not np.array_equal(shared.z,z) or (gradient and shared.jacobian is None):raise ValueError('Shared quantities must match current parameters and derivative request')
        channel=0 if self.component=='res' else 1;pts=points[active]
        for n in (False,True):
            plans=self._topologies(z,pts,n,shared.weights);groups=defaultdict(list);empty=[]
            for i,plan in plans.items():
                if plan is None:empty.append(i)
                else:
                    groups[(len(plan.momentum_indices),len(plan.panel_p))].append(i)
                    counts[active[i]].append(plan.active_panels*len(self.fold.rule.w.nodes))
            for group in groups.values():
                for start in range(0,len(group),self.batch_size):
                    ii=group[start:start+self.batch_size]
                    arrays=[jnp.stack([getattr(plans[i],field) for i in ii]) for field in ('momentum_indices','panel_p','panel_w')]
                    args=(z,pts[ii],n,*arrays,shared.values)
                    if gradient:v,g=self.fold.batch_complete_vg(*args,shared.jacobian);jac[active[ii],channel]+=np.asarray(g)
                    else:v=self.fold.batch_complete(*args)
                    values[active[ii],channel]+=np.asarray(v)
            for start in range(0,len(empty),self.batch_size):
                ii=empty[start:start+self.batch_size]
                if gradient:v,g=self.fold.batch_atom_vg(z,pts[ii],n,shared.values,shared.jacobian);jac[active[ii],channel]+=np.asarray(g)
                else:v=self.fold.batch_atom(z,pts[ii],n,shared.values)
                values[active[ii],channel]+=np.asarray(v)
        return values,jac,counts
