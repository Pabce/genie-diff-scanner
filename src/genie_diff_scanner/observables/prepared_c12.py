"""Prepared quadrature for the eight-control C12 benchmark.

All fixed-input work is evaluated from the physics kernels. RES uses an exact
Omega/Mv factorization; DIS retains live parameter-dependent spline construction
and evaluation at every quadrature node. There is no fitted response surface.

The fast domain requires Wcut above all physical W and reconstructed Wo in the
dataset's nuclear support. Outside that certified domain preparation/evaluation
fails explicitly: use the general moving-boundary observable instead. Other
parameter subsets use the general 100-input C12 interface.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_c12,inelastic_bound as b,res_em,res_basis,dis_join
from genie_diff_scanner.observables import inelastic_c12 as f,c12
from genie_diff_scanner.numerics import spline_quadrature


class Prepared(NamedTuple):
    tensor: object
    res: object
    q2: object
    species: tuple
    fixed: c12.Parameters
    cut_floor: object


def values(plan,theta):
    """(N,4) components; theta order is c12.INITIAL_FIT. Invalid -> NaN."""
    if jnp.shape(theta)!=(8,):raise ValueError('Expected eight initial-fit controls')
    p=plan.fixed
    for name,value in zip(c12.INITIAL_FIT,theta):p=c12.replace(p,name,value)
    return _values_from_parameters(plan,p)


def _values_from_parameters(plan,p):
    """Internal: caller must certify other prepared dependencies remain fixed.

    The generic planner also permits live AGKY multiplicity controls: the
    spline is rebuilt inside AD. Tensor-coordinate changes are handled there.
    """
    theta=jnp.asarray([c12.get(p,name) for name in c12.INITIAL_FIT])
    ds,ns,rs,mv,omega,cut,qs,ms=theta
    c=p.inelastic.common
    dp=p.inelastic.dis
    channels=[]
    for neutron,spec in enumerate(plan.species):
        spline=dis_join.build(dp,c,bool(neutron))
        channels.append(spline_quadrature.integrate(spec,spline,plan.q2.size))
    dis=(channels[0]+channels[1])*ds*ns
    res=(plan.res@jnp.array([omega,1.,1/omega,1/omega**2]))*rs/(1+plan.q2/mv**2)**4
    result=jnp.stack([plan.tensor[:,0]*qs,plan.tensor[:,1]*ms,res,dis],axis=-1)
    valid=jnp.all(jnp.isfinite(theta))&jnp.all(theta>=0)&(mv>0)&(omega>0)&(cut>plan.cut_floor)&(cut<2.9)
    return jnp.where(valid,result,jnp.nan)


def support_ceiling(p,e,ep,co):
    """Conservative analytic W/Wo upper bounds over the native histogram.

    Drop the negative p^2 dependence of bound mass/energy and maximize p.q
    separately. For Wo use an upper numerator and a lower positive offshell
    mass. This overbounds the entire interval, not just sampled nodes.
    """
    n=p.nuclear;c=p.common
    peak=n.density_a*jnp.sqrt(jnp.maximum(0.,1-1/n.density_alpha))
    top=(jnp.floor(nuclear_c12.fermi_momentum(n,peak)*999)+1)/1000
    _,_,q0,q3,q2,_=b.lab_kinematics(c,e,ep,co)
    bounds=[]
    for s in [False,True]:
        en0=nuclear_c12.bound_energy(n,0.,s);ent=nuclear_c12.bound_energy(n,top,s)
        mt=jnp.sqrt(ent*ent-top*top);pdg=c.neutron_mass if s else c.proton_mass
        numerator=2*en0*q0-q2+2*top*q3
        # If numerator is negative, division by the larger mass is the upper bound.
        denom=jnp.where(numerator>=0,mt,en0)
        bounds.extend([jnp.sqrt(jnp.maximum(0.,en0*en0+numerator)),
                       jnp.sqrt(jnp.maximum(0.,pdg*pdg+pdg*numerator/denom))])
    return jnp.max(jnp.stack(bounds))


def node(grid,p,e,ep,co,pn,w,neutron,rule,norms):
    c=p.common;ki,kf,q0,q3,q2,qvec=b.lab_kinematics(c,e,ep,co)
    en=nuclear_c12.bound_energy(p.nuclear,pn,neutron);m=jnp.sqrt(en*en-pn*pn)
    t=jnp.clip((m*m+2*en*q0-q2-w*w)/(2*pn*q3),-1.,1.)
    cosq=qvec[2]/q3;sinq=f._positive_sqrt(1-cosq*cosq)
    aa=(en*e-pn*t*cosq*ki)/m;bb=pn*f._positive_sqrt(1-t*t)*sinq*ki/m
    emin=jnp.stack([b.minimum_energy(c,m,w,q2,neutron,d) for d in [False,True]])
    arg=(aa-emin)/jnp.where(bb>0,bb,1.)
    low=jnp.where(bb>0,f._acos_clipped(arg),jnp.where(aa>emin,0.,jnp.pi))
    phi=low[:,None]+(jnp.pi-low[:,None])*rule.phi.nodes
    er=aa-bb*jnp.cos(phi)
    rr=jax.vmap(lambda energy:res_basis.coefficients(p.res,c,energy,w,q2,neutron,norms))(er[0])
    # wcut=0 disables both join factors while retaining the same physical floors.
    dd=jax.vmap(lambda energy:b.dis_raw(grid,p.dis._replace(scale=1.),c._replace(wcut=0.),
                                      p.nuclear_dis,energy,m,w,q2,neutron))(er[1])
    jac=2*m*jnp.sqrt(jnp.maximum(er*er-c.electron_mass**2,0.))*kf/w
    measure=6*(1-low/jnp.pi)*w/(2*pn*q3)
    res=jnp.sum(rr*(jac[0]*rule.phi.weights)[:,None],axis=0)*measure[0]
    dis=jnp.sum(dd*jac[1]*rule.phi.weights)*measure[1]
    pdg=c.neutron_mass if neutron else c.proton_mass
    wo=jnp.sqrt(jnp.maximum(0.,pdg*pdg+(w*w-m*m)*pdg/m))
    # Certify that removing per-resonance max(value,0) did not change the basis.
    energy=aa-bb*jnp.cos(low[0]);v=(w*w-pdg*pdg+q2)/(2*pdg)
    longitudinal=(2*energy-v)**2-(v*v+q2)
    positive=(longitudinal>=-1e-12)|(low[0]>=jnp.pi)
    return res,wo,dis,positive


_nodes=jax.jit(jax.vmap(node,in_axes=(None,None,None,None,None,0,0,None,None,None)),static_argnames=('neutron',))
_edges=jax.jit(jax.vmap(f.w_boundaries,in_axes=(None,None,0,None,None,0,0)))
_momentum=jax.jit(f.momentum_boundaries)


def prepare_point(model,params,point,rule,*,chunk=4096):
    """Host preparation, with bounded device batches; no fitted controls frozen."""
    p=params.inelastic;e,ep,co=map(float,point)
    if not bool(f.valid(p,e,ep,co)&f.join_valid(p,'scanner_cached')):raise ValueError('Invalid point/parameters')
    ceiling=float(support_ceiling(p,e,ep,co))
    if p.common.wcut<=ceiling:raise ValueError('Wcut intersects nuclear support: use general moving-boundary fold')
    weights,atom=nuclear_c12.momentum_weights(p.nuclear);weights=np.asarray(weights);atom=float(atom)
    norms=res_em.normalizations(p.res,p.common,rule.normalization)
    _,kf,q0,q3,q2,_=b.lab_kinematics(p.common,e,ep,co)
    q0,q3,q2=map(float,(q0,q3,q2))
    tensor,status=c12._tensors(model,params._replace(qe_scale=1.,mec_scale=1.),e,ep,co)
    if np.any(~np.isin(np.asarray(status),[0,1])):raise ValueError('Tensor component invalid')
    moment=np.zeros(4);species=[]
    if q2<p.common.q2_min:return dict(tensor=np.asarray(tensor),res=moment,q2=q2,ceiling=ceiling,species=[(np.zeros(1),np.zeros(1))]*2)
    for neutron in [False,True]:
        edges=np.asarray(_momentum(model.pdf,p,e,ep,co,neutron,None));width=np.diff(edges);mid=(edges[1:]+edges[:-1])/2
        idx=np.clip(np.floor(mid*1000).astype(int)-1,0,len(weights)-1)
        active=(width>1e-15)&(mid>=.001)&(weights[idx]>0)
        lo=edges[:-1][active];width=width[active];idx=idx[active]
        pn=(lo[:,None]+width[:,None]*np.asarray(rule.momentum.nodes)).ravel()
        pw=(width[:,None]*weights[idx,None]*1000*np.asarray(rule.momentum.weights)).ravel()
        en=np.asarray(nuclear_c12.bound_energy(p.nuclear,pn,neutron));m=np.sqrt(en*en-pn*pn)
        center=m*m+2*en*q0-q2;spread=2*pn*q3
        lower=np.maximum(p.common.neutron_mass+2e-6,np.sqrt(np.maximum(center-spread,1e-30)))
        upper=np.maximum(lower,np.sqrt(np.maximum(center+spread,1e-30)))
        we=np.asarray(_edges(model.pdf,p,m,q2,neutron,lower,upper));ww=np.diff(we)
        ii,jj=np.nonzero(ww>1e-15)
        wn=(we[ii,jj,None]+ww[ii,jj,None]*np.asarray(rule.w.nodes)).ravel()
        pnodes=np.repeat(pn[ii],len(rule.w.nodes))
        quadrature=(pw[ii,None]*ww[ii,jj,None]*np.asarray(rule.w.weights)).ravel()
        outw=[];outk=[]
        for start in range(0,len(wn),chunk):
            stop=min(start+chunk,len(wn));size=stop-start
            ps=np.pad(pnodes[start:stop],(0,chunk-size),mode='edge');ws=np.pad(wn[start:stop],(0,chunk-size),mode='edge')
            r,wo,k,positive=_nodes(model.pdf,p,e,ep,co,ps,ws,neutron,rule,norms)
            r,wo,k,positive=map(lambda x:np.asarray(x)[:size],(r,wo,k,positive))
            if not positive.all():raise ValueError('Helicity positivity certificate failed')
            measure=quadrature[start:stop];moment+=(r*measure[:,None]).sum(axis=0)
            keep=k>0;outw.extend(wo[keep]);outk.extend((k*measure)[keep])
        # The tiny native empty-grid fallback atom has p=0 and no angular average.
        en=float(nuclear_c12.bound_energy(p.nuclear,0.,neutron));w2=en*en+2*en*q0-q2
        w=np.sqrt(max(w2,1e-30));pdg=p.common.neutron_mass if neutron else p.common.proton_mass
        if w>p.common.neutron_mass+2e-6:
            jac=2*en*np.sqrt(e*e-p.common.electron_mass**2)*float(kf)/w
            if e>float(b.minimum_energy(p.common,en,w,q2,neutron,False)):
                moment+=atom*6*jac*np.asarray(res_basis.coefficients(p.res,p.common,e,w,q2,neutron,norms))
            if e>float(b.minimum_energy(p.common,en,w,q2,neutron,True)):
                bare=float(b.dis_raw(model.pdf,p.dis._replace(scale=1.),p.common._replace(wcut=0.),p.nuclear_dis,e,en,w,q2,neutron))
                outw.append(np.sqrt(pdg*pdg+(w*w-en*en)*pdg/en));outk.append(atom*6*jac*bare)
        species.append((np.asarray(outw),np.asarray(outk)))
    return dict(tensor=np.asarray(tensor),res=moment,q2=q2,ceiling=ceiling,species=species)


def assemble(points,params):
    ss=[spline_quadrature.prepare([p['species'][n] for p in points]) for n in range(2)]
    return Prepared(jnp.asarray(np.stack([p['tensor'] for p in points])),jnp.asarray(np.stack([p['res'] for p in points])),
                    jnp.asarray([p['q2'] for p in points]),tuple(ss),params,jnp.asarray(max(p['ceiling'] for p in points)))
