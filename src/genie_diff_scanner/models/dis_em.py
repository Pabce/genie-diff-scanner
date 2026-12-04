"""Elementary G21 electron DIS: BY + GRV98 LO + direct AGKY suppression.

No nuclear modification or folding is included. Native legacy F1/F2 relations,
RWhitlow and the finite electron mass terms are retained. See docs/RES_DIS.md.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
from genie_diff_scanner.assets.grv98 import evaluate, diagonal_crossings
from genie_diff_scanner.models.inelastic_common import mass, supported, common_valid, on_boundary
from genie_diff_scanner.models.tensor_em import Prediction, OK, NONSMOOTH, INVALID, GEV2_TO_NB


class Parameters(NamedTuple):
    scale: float = 1.
    nrb_scale: float = 1.
    a: float = .538
    b: float = .305
    cs_u: float = .363
    cs_d: float = .621
    cv1_u: float = .291
    cv2_u: float = .189
    cv1_d: float = .202
    cv2_d: float = .255
    x0: float = -.00817
    x1: float = .0506
    x2: float = .0798
    pdf_q2_min: float = .8 # shared BYStrucFunc/BYPDF minimum
    f1f2_q2_min: float = .8
    weinberg_angle: float = .501716712132
    kno_alpha: tuple = (.4,-.2)
    kno_beta: tuple = (1.42,1.42)
    levy_c: tuple = (7.93,5.22)
    mult2: tuple = (.1,.3)
    mult3: tuple = (1.,1.)


def scaling_variable(p,c,x,q2):
    return 2*x*(q2+p.b)/(q2*(1+jnp.sqrt(1+(2*c.proton_mass*x)**2/q2))+2*p.a*x)


def r_whitlow(x,q2):
    qr=jnp.maximum(q2,.35)
    r=.0635/jnp.log(qr/.04)*(1+12*qr/(qr+1)*.125**2/(.125**2+x*x))+.5747/qr-.3534/(qr*qr+.09)
    return jnp.maximum(r,0)*jnp.where(q2<.35,3.207*q2/(q2*q2+1),1.)


def structure_functions(grid,p,c,x,q2,neutron):
    xi=scaling_variable(p,c,x,q2)
    uv,dv,us,ds,ss,_=evaluate(grid,xi,jnp.maximum(q2,p.pdf_q2_min))
    delta=p.x0+p.x1*xi+p.x2*xi*xi
    rv=uv/jnp.where(uv+dv!=0,uv+dv,1.)
    rs=us/jnp.where(us+ds!=0,us+ds,1.)
    uv,dv=uv/(1+delta*rv),(dv+uv*delta)/(1+delta*rv)
    us,ds=us/(1+delta*rs),(ds+us*delta)/(1+delta*rs)
    gd2=(1+q2/.71)**(-4)
    uv*= (1-gd2)*(q2+p.cv2_u)/(q2+p.cv1_u)
    dv*= (1-gd2)*(q2+p.cv2_d)/(q2+p.cv1_d)
    us*=q2/(q2+p.cs_u);ds*=q2/(q2+p.cs_d);ss*=q2/(q2+p.cs_d)
    u=jnp.where(neutron,dv+2*ds,uv+2*us);d=jnp.where(neutron,uv+2*us,dv+2*ds)
    f2=(4*u+d+2*ss)/9
    mn=(c.proton_mass+c.neutron_mass)/2
    correction=(1+4*mn*mn*xi*xi/jnp.maximum(q2,p.f1f2_q2_min))/(1+r_whitlow(x,q2))
    return f2*correction/(2*xi),f2,f2/xi


def quark_structure(grid,p,c,x,q2,neutron):
    """structure_functions and quark_shares from one evaluation of the distributions: ((F1, F2, F5), shares)."""
    xi=scaling_variable(p,c,x,q2)
    uv,dv,us,ds,ss,_=evaluate(grid,xi,jnp.maximum(q2,p.pdf_q2_min))
    delta=p.x0+p.x1*xi+p.x2*xi*xi
    rv=uv/jnp.where(uv+dv!=0,uv+dv,1.)
    rs=us/jnp.where(us+ds!=0,us+ds,1.)
    uv,dv=uv/(1+delta*rv),(dv+uv*delta)/(1+delta*rv)
    us,ds=us/(1+delta*rs),(ds+us*delta)/(1+delta*rs)
    gd2=(1+q2/.71)**(-4)
    uv*= (1-gd2)*(q2+p.cv2_u)/(q2+p.cv1_u)
    dv*= (1-gd2)*(q2+p.cv2_d)/(q2+p.cv1_d)
    us*=q2/(q2+p.cs_u);ds*=q2/(q2+p.cs_d);ss*=q2/(q2+p.cs_d)
    u=jnp.where(neutron,dv+2*ds,uv+2*us);d=jnp.where(neutron,uv+2*us,dv+2*ds)
    f2=(4*u+d+2*ss)/9
    mn=(c.proton_mass+c.neutron_mass)/2
    correction=(1+4*mn*mn*xi*xi/jnp.maximum(q2,p.f1f2_q2_min))/(1+r_whitlow(x,q2))
    up_valence,up_sea=jnp.where(neutron,dv,uv),jnp.where(neutron,ds,us)
    down_valence,down_sea=jnp.where(neutron,uv,dv),jnp.where(neutron,us,ds)
    parts=jnp.stack([4*up_valence,4*up_sea,4*up_sea,down_valence,down_sea,down_sea,ss,ss])
    total=jnp.sum(parts)
    return (f2*correction/(2*xi),f2,f2/xi),jnp.where(total>0,parts/jnp.where(total>0,total,1.),0.)


def quark_shares(grid,p,c,x,q2,neutron):
    """Share of F2, hence of the cross section, of each struck quark of GENIE's electromagnetic
    interaction list: u valence, u sea, ubar, d valence, d sea, dbar, s, sbar. The distributions
    are those of structure_functions, step by step; they add up to 9 F2."""
    xi=scaling_variable(p,c,x,q2)
    uv,dv,us,ds,ss,_=evaluate(grid,xi,jnp.maximum(q2,p.pdf_q2_min))
    delta=p.x0+p.x1*xi+p.x2*xi*xi
    rv=uv/jnp.where(uv+dv!=0,uv+dv,1.)
    rs=us/jnp.where(us+ds!=0,us+ds,1.)
    uv,dv=uv/(1+delta*rv),(dv+uv*delta)/(1+delta*rv)
    us,ds=us/(1+delta*rs),(ds+us*delta)/(1+delta*rs)
    gd2=(1+q2/.71)**(-4)
    uv*= (1-gd2)*(q2+p.cv2_u)/(q2+p.cv1_u)
    dv*= (1-gd2)*(q2+p.cv2_d)/(q2+p.cv1_d)
    us*=q2/(q2+p.cs_u);ds*=q2/(q2+p.cs_d);ss*=q2/(q2+p.cs_d)
    # in a neutron the up quarks carry the proton's down distributions
    up_valence,up_sea=jnp.where(neutron,dv,uv),jnp.where(neutron,ds,us)
    down_valence,down_sea=jnp.where(neutron,uv,dv),jnp.where(neutron,us,ds)
    parts=jnp.stack([4*up_valence,4*up_sea,4*up_sea,down_valence,down_sea,down_sea,ss,ss])
    total=jnp.sum(parts)
    return jnp.where(total>0,parts/jnp.where(total>0,total,1.),0.)


def multiplicity_suppression(p,c,w,neutron):
    """Normalized discrete Levy probabilities, then low-multiplicity weights.

    The integer maximum creates real jumps. Integrals must split at each
    neutron_mass + (n-1)*charged_pion_mass, retaining those moving endpoints.
    """
    i=jnp.asarray(neutron,dtype=int)
    mean=1.5*(jnp.asarray(p.kno_alpha)[i]+2*jnp.asarray(p.kno_beta)[i]*jnp.log(w))
    cc=jnp.asarray(p.levy_c)[i]
    n=jnp.arange(2,19,dtype=jnp.float64)
    nmax=jnp.minimum(jnp.floor(1+(w-c.neutron_mass)/c.charged_pion_mass),18)
    # Inputs are required to give positive mean throughout the evaluated domain.
    mean=jnp.where(nmax>2,mean,1.)
    x=cc*n/mean+1
    logp=jnp.log(2.)-cc+x*jnp.log(cc)-gammaln(x)-jnp.log(mean)
    logp=jnp.where(n<=nmax,logp,-jnp.inf)
    probs=jax.nn.softmax(logp)
    weights=jnp.ones(17).at[0].set(jnp.asarray(p.mult2)[i]).at[1].set(jnp.asarray(p.mult3)[i])
    return jnp.where(nmax<=2,jnp.asarray(p.mult2)[i],jnp.sum(probs*weights))


def bare(grid,p,c,energy,w,q2,neutron):
    m=mass(c,neutron);v=(w*w-m*m+q2)/(2*m);y=v/energy;x=q2/(2*m*v)
    f1,f2,f5=structure_functions(grid,p,c,x,q2,neutron)
    ml2=c.electron_mass**2
    t1=y*(x*y+ml2/(2*energy*m))
    t2=1-y-m*x*y/(2*energy)-ml2/(4*energy**2)
    t5=-ml2/(2*m*energy)
    front=c.alpha**2*jnp.pi*m*energy/(2*jnp.sin(p.weinberg_angle)**4*q2*q2)
    jac=w/(2*m*m*energy*energy*y)
    return jnp.maximum(front*(t1*f1+t2*f2+t5*f5),0)*jac*p.scale*GEV2_TO_NB


def raw(grid,p,c,energy,w,q2,neutron):
    threshold=c.neutron_mass+c.charged_pion_mass+.001
    sup=jax.lax.cond((w>threshold)&(w<c.wcut),lambda:p.nrb_scale*multiplicity_suppression(p,c,w,neutron),lambda:jnp.asarray(1.))
    return jnp.where(w>threshold,bare(grid,p,c,energy,w,q2,neutron)*sup,0.)


def parameters_valid(p,c):
    leaves=jnp.concatenate([jnp.ravel(jnp.asarray(x)) for x in p])
    positive=jnp.asarray((p.a,p.b,p.cs_u,p.cs_d,p.cv1_u,p.cv2_u,p.cv1_d,p.cv2_d,p.pdf_q2_min,p.f1f2_q2_min))
    return (common_valid(c)&jnp.all(jnp.isfinite(leaves))&jnp.all(positive>0)&
            (p.scale>=0)&(p.nrb_scale>=0)&(p.weinberg_angle>0)&(p.weinberg_angle<jnp.pi/2)&
            jnp.all(jnp.asarray(p.levy_c)>0)&jnp.all(jnp.asarray(p.mult2)>=0)&jnp.all(jnp.asarray(p.mult3)>=0))


def density(grid,p,c,energy,w,q2,neutron):
    i=jnp.asarray(neutron,dtype=int)
    mean=jnp.asarray(p.kno_alpha)[i]+2*jnp.asarray(p.kno_beta)[i]*jnp.log(jnp.maximum(w,1e-30))
    valid=(((neutron==False)|(neutron==True))&parameters_valid(p,c)&jnp.all(jnp.isfinite(jnp.asarray((energy,w,q2))))&
           (energy>c.electron_mass)&(w>0)&(q2>0)&((w>=c.wcut)|(w<c.neutron_mass+2*c.charged_pion_mass)|(mean>0)))
    def calculate():
        val=jax.lax.cond(supported(c,energy,w,q2,neutron),lambda:raw(grid,p,c,energy,w,q2,neutron),lambda:jnp.asarray(0.))
        thresholds=c.neutron_mass+jnp.arange(1,18)*c.charged_pion_mass
        edge=on_boundary(c,energy,w,q2,neutron)|(w==c.wcut)|(q2==c.q2_min)|jnp.any(w==thresholds)|(w==thresholds[0]+.001)
        m=mass(c,neutron);x=q2/(w*w-m*m+q2);xi=scaling_variable(p,c,x,q2)
        edge |= jnp.any(xi==grid.x)|(q2==p.pdf_q2_min)|(q2==p.f1f2_q2_min)|(q2==.35)|jnp.any(q2==grid.q2)
        edge |= jnp.any(xi==diagonal_crossings(grid,jnp.maximum(q2,p.pdf_q2_min)))
        edge |= (q2<.8)&(p.pdf_q2_min==.8)
        return Prediction(jnp.reshape(val,(1,)),jnp.where(edge,NONSMOOTH,OK))
    return jax.lax.cond(valid,calculate,lambda:Prediction(jnp.full(1,jnp.nan),jnp.asarray(INVALID)))


def value_and_jacobian(grid,p,c,energy,w,q2,neutron):
    result=density(grid,p,c,energy,w,q2,neutron)
    g=jax.jacrev(lambda pp:density(grid,pp,c,energy,w,q2,neutron).channels)(p)
    return result,jax.tree.map(lambda v:jnp.where(result.status==OK,v,jnp.nan),g)
