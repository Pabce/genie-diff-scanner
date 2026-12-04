"""Direct RES integration with W outside the native momentum histogram.

Only three nuclear/finite-electron-mass moments enter the hadronic contraction.
They are integrated within each native 1 MeV momentum bin at fixed W. Hadronic
coefficients, line shapes and width caps are then evaluated once per W node.
This module performs direct quadrature; it stores no response interpolation.
"""
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_c12,res_em,res_basis,inelastic_bound as b
from genie_diff_scanner.models.inelastic_common import mass
from genie_diff_scanner.observables import angular_c12 as angular,inelastic_c12 as f
from genie_diff_scanner.observables.res_cumulative import atom


@dataclass(frozen=True)
class Rules:
    momentum: int = 3
    w: int = 16
    phi: int = 6
    normalization: int = 256
    # Optional exact partitions at every native-bin support crossing.
    support_stride: int = 0
    boundary_neighbors: int = 1

    def __post_init__(self):
        for value in (self.momentum,self.w,self.phi,self.normalization,self.support_stride,self.boundary_neighbors):
            if isinstance(value,bool) or not isinstance(value,int):raise ValueError('Integer rules required')
        if min(self.momentum,self.w,self.phi,self.normalization)<2 or min(self.support_stride,self.boundary_neighbors)<0:
            raise ValueError('Invalid RES W-outer rule')


def momentum_interval(p,point,w,neutron):
    """Inverse off-shell W support; empty intervals have safe zero derivatives."""
    _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point)
    ma=p.nuclear.target_mass;mr=jnp.asarray(p.nuclear.remnant_masses)[jnp.asarray(neutron,dtype=int)]
    aa=ma*ma+mr*mr+2*ma*q0-q2;bb=ma+q0;cc=bb*bb-q3*q3
    dd=(aa-w*w)/2;disc=dd*dd-cc*mr*mr
    root=f._positive_sqrt(disc)
    low=jnp.abs(dd*q3-bb*root)/cc;high=(dd*q3+bb*root)/cc
    valid=(cc>0)&(dd>0)&(disc>0)
    return jnp.where(valid,low,0.),jnp.where(valid,high,0.)


def boundaries(p,point,neutron,pmax,extra_momenta,boundary_neighbors=1):
    """Live W support, RES caps/masses and optional histogram-edge crossings."""
    c=p.common;r=p.res
    _,_,q0,q3,q2,_=b.lab_kinematics(c,*point)
    ma=p.nuclear.target_mass;mr=jnp.asarray(p.nuclear.remnant_masses)[jnp.asarray(neutron,dtype=int)]
    turn=jnp.clip(q3*mr/jnp.sqrt((ma+q0)**2-q3*q3),.001,pmax)
    def limit(pn,sign):
        en=nuclear_c12.bound_energy(p.nuclear,pn,neutron)
        return f._positive_sqrt(en*en-pn*pn+2*en*q0-q2+sign*2*pn*q3)
    floor=jnp.maximum(c.neutron_mass+2e-6,(c.proton_mass+c.neutron_mass)/2+c.neutral_pion_mass)
    lo=jnp.maximum(floor,limit(pmax,-1))
    hi=jnp.maximum(lo,jnp.minimum(c.wcut,limit(turn,1)))
    caps=jnp.asarray(r.masses)+jnp.asarray(r.widths)*jnp.minimum(jnp.asarray(r.nwidths)[jnp.asarray(res_em.INDEX)],r.nwidths[1])
    pn=jnp.r_[.001,pmax,turn,extra_momenta]
    fixed=jnp.r_[jnp.asarray(r.masses),limit(pn,-1),limit(pn,1)]
    live=jnp.r_[caps,c.wcut]
    if boundary_neighbors:
        bins=jnp.arange(1,int(round(pmax*1000))+1)/1000.
        crossings=jnp.sort(jnp.r_[limit(bins,-1),limit(bins,1)])
        at=jnp.searchsorted(crossings,live)
        take=jnp.clip(at[:,None]+jnp.arange(-boundary_neighbors,boundary_neighbors)[None,:],0,len(crossings)-1)
        fixed=jnp.r_[fixed,crossings[take].ravel()]
    # An artificial knot coincident with a physical moving cap must carry
    # that cap's tangent on BOTH adjacent intervals. Otherwise omitting the
    # collapsed partition loses a boundary flux, although its value is zero.
    near=jnp.abs(fixed[:,None]-live[None,:])<=32*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.abs(live))[None,:]
    fixed=jnp.where(jnp.any(near,axis=1),live[jnp.argmax(near,axis=1)],fixed)
    features=jnp.r_[lo,hi,caps,fixed]
    return jnp.sort(jnp.clip(features,lo,hi))


def bin_moments(p,point,w,bin_number,neutron,rule):
    """Three moments over one clipped native bin, before its probability."""
    lower,upper=momentum_interval(p,point,w,neutron)
    lo=jnp.maximum(lower,bin_number/1000.)
    hi=jnp.maximum(lo,jnp.minimum(upper,(bin_number+1)/1000.))
    pn=lo+(hi-lo)*rule.momentum.nodes
    def at(pp):
        g=angular.geometry(p,point,pp,w,neutron,False)
        moments=angular.moments(p.common,g,rule)*6*g.mass*g.kf/(pp*g.q3)
        pdg=mass(p.common,neutron);v=(w*w-pdg*pdg+g.q2)/(2*pdg)
        minimum=g.center-g.amplitude*jnp.cos(g.lower)
        positive=((2*minimum-v)**2-(v*v+g.q2)>=-1e-12)|(g.lower>=jnp.pi)
        return jnp.where(positive,moments,jnp.nan)
    values=jax.vmap(at)(pn)
    result=1000*(hi-lo)*jnp.tensordot(rule.momentum.weights,values,axes=(0,0))
    return jnp.where(hi>lo,result,jnp.zeros(3))


def hadronic_channels(p,w,q2,neutron,norms):
    """Uncapped E*^-k coefficients per resonance, with live normalizations."""
    r=p.res;c=p.common
    coefficients=res_basis.energy_coefficients(c,w,q2,neutron)
    mr=jnp.asarray(r.masses);wr=jnp.asarray(r.widths)
    line=res_em.line_shape(w,mr,wr,jnp.asarray(res_em.ORBITAL),c)/norms
    omega=jnp.asarray([r.omega,1.,1/r.omega,1/r.omega**2])
    return jnp.einsum('kor,o,r->kr',coefficients,omega,line)*r.scale/(1+q2/r.mv**2)**4


def upper_limits(p):
    r=p.res
    caps=jnp.asarray(r.masses)+jnp.asarray(r.widths)*jnp.minimum(jnp.asarray(r.nwidths)[jnp.asarray(res_em.INDEX)],r.nwidths[1])
    return jnp.minimum(p.common.wcut,caps)


def hadronic(p,w,q2,neutron,norms):
    """Three capped E*^-k coefficients with all live RES controls."""
    return jnp.sum(jnp.where(w<=upper_limits(p),hadronic_channels(p,w,q2,neutron,norms),0.),axis=1)


@dataclass
class Topology:
    panels: object
    panel_mask: object
    w_index: object
    bins: object
    pair_mask: object
    active_w: int
    active_pairs: int


class RESWFold:
    """Direct, unchecked two-component adapter matching SparseFold.

    Parameters/GENIE constraints and current-vector value/gradient refinement
    remain caller duties. Host selection retains only interval indices; every
    boundary, probability and normalization remains live inside the derivative.
    """
    component='res'

    def __init__(self,model,bound,rules=Rules(),shared_factory=None):
        # The volume/boundary split below is certified for the reviewed XML
        # scope. New nuclear masses, density shapes or common constants would
        # also move the lower/support boundaries and need their own fluxes.
        allowed={'inelastic.common.wcut','inelastic.nuclear.r0',
                 'inelastic.res.scale','inelastic.res.mv','inelastic.res.omega',
                 'inelastic.res.nwidths.0','inelastic.res.nwidths.1','inelastic.res.nwidths.2'}
        for control in bound.controls:
            if control.canonical.startswith(('inelastic.common.','inelastic.nuclear.','inelastic.res.')) and control.canonical not in allowed:
                raise NotImplementedError('RES W-outer boundary derivative is not implemented for '+control.canonical)
        self.model,self.bound,self.rules,self.shared_factory=model,bound,rules,shared_factory
        self.rule=rule=f.rules(rules.momentum,rules.w,rules.phi,rules.normalization)
        fixed=bound.fixed.inelastic.nuclear
        peak=float(fixed.density_a)*np.sqrt(max(0.,1-1/float(fixed.density_alpha)))
        maximum=float(nuclear_c12.fermi_momentum(fixed,peak))
        self.bins=np.arange(1,int(np.floor(maximum*999))+1)
        if not len(self.bins) or maximum>=.99:raise ValueError('Unsupported native momentum support')
        self.pmax=(self.bins[-1]+1)/1000.
        extra=self.bins[::rules.support_stride]/1000. if rules.support_stride else np.empty(0)
        self.edges=jax.jit(lambda z,point,n:boundaries(bound.unpack(z).inelastic,point,n,self.pmax,jnp.asarray(extra),rules.boundary_neighbors),static_argnums=2)
        def nodes(z,point,n,panels,mask):
            edges=boundaries(bound.unpack(z).inelastic,point,n,self.pmax,jnp.asarray(extra),rules.boundary_neighbors)
            lo=edges[panels];width=(edges[panels+1]-lo)*mask
            w=lo[:,None]+width[:,None]*rule.w.nodes
            weight=width[:,None]*rule.w.weights
            return w.ravel(),weight.ravel()
        self.nodes=jax.jit(nodes,static_argnums=2)
        def moments_at(z,point,n,ws,w_index,bins,pair_mask):
            p=bound.unpack(z).inelastic
            probability,_=nuclear_c12.momentum_weights(p.nuclear)
            values=jax.vmap(lambda w,bin_number:bin_moments(p,point,w,bin_number,n,rule))(ws[w_index],bins)
            values*=probability[bins-1,None]*pair_mask[:,None]
            integrated=jnp.zeros((len(ws),3)).at[w_index].add(values)
            return integrated
        def continuous(z,point,n,panels,panel_mask,w_index,bins,pair_mask,norms):
            p=bound.unpack(z).inelastic
            # The endpoint flux below supplies the full derivative of these
            # moving integration limits. AD here computes the volume term at
            # fixed W nodes; it does NOT discard the boundary derivative.
            ws,ww=nodes(jax.lax.stop_gradient(z),point,n,panels,panel_mask)
            integrated=moments_at(z,point,n,ws,w_index,bins,pair_mask)
            q2=b.lab_kinematics(p.common,*point)[4]
            coefficients=jax.vmap(lambda w:hadronic(p,w,q2,n,norms))(ws)
            return jnp.sum(ww*jnp.sum(integrated*coefficients,axis=1))
        self.continuous=jax.jit(continuous,static_argnums=2)
        self.continuous_vg=jax.jit(jax.value_and_grad(continuous,argnums=(0,8)),static_argnums=2)
        def flux(z,point,n,representatives,inverse,w_index,bins,pair_mask,norms):
            p=bound.unpack(z).inelastic;ws=upper_limits(p)[representatives]
            integrated=moments_at(z,point,n,ws,w_index,bins,pair_mask)
            q2=b.lab_kinematics(p.common,*point)[4]
            coefficients=jax.vmap(lambda w:hadronic_channels(p,w,q2,n,norms))(ws)
            result=jnp.einsum('wk,wkr->wr',integrated,coefficients)
            return result[inverse,jnp.arange(18)]
        self.flux=jax.jit(flux,static_argnums=2)
        self.upper=jax.jit(lambda z:upper_limits(bound.unpack(z).inelastic))
        self.upper_jac=jax.jit(jax.jacfwd(lambda z:upper_limits(bound.unpack(z).inelastic)))
        self.atom=jax.jit(lambda z,point,norms:atom(bound.unpack(z).inelastic,point,norms))
        self.atom_vg=jax.jit(jax.value_and_grad(lambda z,point,norms:atom(bound.unpack(z).inelastic,point,norms),argnums=(0,2)))
        norms=lambda z:res_em.normalizations(bound.unpack(z).inelastic.res,bound.unpack(z).inelastic.common,rule.normalization)
        self.norms=jax.jit(norms);self.norms_jac=jax.jit(jax.jacfwd(norms))
        self.weights=jax.jit(lambda z:nuclear_c12.momentum_weights(bound.unpack(z).inelastic.nuclear)[0])
        self.interval=jax.jit(jax.vmap(lambda z,point,w,n:momentum_interval(bound.unpack(z).inelastic,point,w,n),in_axes=(None,None,0,None)),static_argnums=3)

    def topology(self,z,point,n,weights):
        edges=np.asarray(self.edges(z,point,n));indices=np.flatnonzero(np.diff(edges)>1e-15)
        if not len(indices):return None
        size=2**int(np.ceil(np.log2(len(indices))))
        panels=np.pad(indices,(0,size-len(indices)),mode='edge');mask=np.arange(size)<len(indices)
        ws,_=self.nodes(z,point,n,panels,mask)
        pairs=self.pairs(z,point,n,ws,weights,len(indices)*self.rules.w)
        if pairs is None:return None
        wi,bi,pm,count=pairs
        return Topology(jnp.asarray(panels),jnp.asarray(mask),wi,bi,pm,len(indices)*self.rules.w,count)

    def pairs(self,z,point,n,ws,weights,active_w=None):
        lo,hi=map(np.asarray,self.interval(z,point,ws,n))
        active=(hi[:,None]>self.bins[None,:]/1000.)&(lo[:,None]<(self.bins[None,:]+1)/1000.)
        active&=(weights[self.bins-1]>0)[None,:]
        if active_w is not None:active[active_w:]=False
        wi,bi=np.nonzero(active);count=len(wi)
        if not count:return None
        size=2**int(np.ceil(np.log2(count)))
        return (jnp.asarray(np.pad(wi,(0,size-count),mode='edge')),
                jnp.asarray(np.pad(self.bins[bi],(0,size-count),mode='edge')),jnp.asarray(np.arange(size)<count),count)

    def evaluate(self,z,point,gradient=True,shared=None):
        z=np.asarray(z);point=np.asarray(point);c=self.bound.fixed.inelastic.common
        if point.shape!=(3,) or not np.isfinite(point).all() or not (point[0]>=point[1]>c.electron_mass and abs(point[2])<=1):
            raise ValueError('Invalid kinematics')
        if float(b.lab_kinematics(c,*point)[4])<c.q2_min:return np.zeros(2),np.zeros((2,len(z))),[]
        if shared is not None:
            if not np.array_equal(shared.z,z) or (gradient and shared.jacobian is None):raise ValueError('Shared quantities must match current parameters and derivative request')
            norms=shared.values.norms;norm_jac=shared.jacobian[0] if gradient else None;weights=shared.weights
        else:
            norms=self.norms(z);norm_jac=self.norms_jac(z) if gradient else None;weights=np.asarray(self.weights(z))
        if gradient:value,(jac,norm_cot)=self.atom_vg(z,point,norms);jac=np.asarray(jac).copy();norm_cot=np.asarray(norm_cot).copy()
        else:value=self.atom(z,point,norms);jac=np.zeros(len(z));norm_cot=None
        value=float(value);counts=[]
        if gradient:
            upper=np.asarray(self.upper(z));unique,representatives,inverse=np.unique(upper,return_index=True,return_inverse=True)
            upper_jac=np.asarray(self.upper_jac(z))
        for n in (False,True):
            plan=self.topology(z,point,n,weights)
            if plan is None:continue
            args=(z,point,n,plan.panels,plan.panel_mask,plan.w_index,plan.bins,plan.pair_mask,norms)
            if gradient:
                v,(g,ng)=self.continuous_vg(*args);jac+=np.asarray(g);norm_cot+=np.asarray(ng)
            else:v=self.continuous(*args)
            value+=float(v);counts.append(plan.active_pairs*self.rules.momentum)
            if gradient:
                pairs=self.pairs(z,point,n,unique,weights)
                if pairs is not None:
                    wi,bi,mask,count=pairs
                    boundary=self.flux(z,point,n,representatives,inverse,wi,bi,mask,norms)
                    jac+=np.asarray(boundary)@upper_jac
                    counts.append(count*self.rules.momentum)
        if gradient:jac+=norm_cot@np.asarray(norm_jac)
        return np.array([value,0.]),np.stack([jac,np.zeros(len(z))]),counts
