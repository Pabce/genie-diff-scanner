"""Restricted stationary observables of the literal GENIE P33 density.

Owning source: GENIE b230cbdd P33PaschosLalakulichPXSec.cxx. The outgoing
map follows KineUtils.cxx's stationary WQ2/Tlctl Jacobian. A declared WQ2
box is a separate observable; generic RESXSec's full domain includes an open
charged-pion square-root NaN region and is not replaced by this restriction.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import res_p33 as p33
from .free_weak import LEPTON_MASSES, weak_q2_limits
from .res_mk_panels import continuous_panels
from genie_diff_scanner.core.contracts import Status


def _selectors(current,probe,hit,scattering_centers):
    if current not in ('CC','NC') or probe not in (12,-12,14,-14,16,-16) or hit not in (2212,2112):
        raise ValueError('Six weak probes and stationary p/n are required')
    if type(scattering_centers) is not int or scattering_centers<0:
        raise ValueError('Explicit nonnegative integer species count required')


def _valid(parameters,constants,energy):
    if set(parameters)!=set(p33.PARAMETER_KEYS):raise ValueError('All four P33 coordinates required')
    valid=jnp.isfinite(energy)&(energy>0)
    for value in parameters.values():valid &= jnp.isfinite(value)
    for value in constants:valid &= jnp.isfinite(value)&(value>0)
    return valid&(parameters['RES-Ma']>0)&(parameters['RES-Mv']>0)


def to_wq2(energy,eprime,cosine,*,nucleon_mass,final_mass):
    """Stationary massless-incident map, including the azimuth-integrated Jacobian."""
    e,ep,c,m,ml=map(jnp.asarray,(energy,eprime,cosine,nucleon_mass,final_mass))
    p2=ep*ep-ml*ml;momentum=jnp.sqrt(jnp.where(p2>0,p2,1.))
    q=2*e*(ep-momentum*c)-ml*ml;w2=m*m+2*m*(e-ep)-q
    w=jnp.sqrt(jnp.where(w2>0,w2,1.))
    valid=jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(m)&jnp.isfinite(ml)
    valid &= (e>0)&(m>0)&(ml>=0)&(ep>ml)&(jnp.abs(c)<=1)&(w2>0)
    return tuple(jnp.where(valid,x,jnp.nan) for x in (w,q,2*m*e*momentum/w))


def from_wq2(energy,w,q2,*,nucleon_mass,final_mass):
    """Inverse stationary map; a nonphysical cosine remains visible to the caller."""
    e,w,q,m,ml=map(jnp.asarray,(energy,w,q2,nucleon_mass,final_mass))
    ep=e-(w*w-m*m+q)/(2*m);p2=ep*ep-ml*ml
    momentum=jnp.sqrt(jnp.where(p2>0,p2,1.))
    cosine=(2*e*ep-q-ml*ml)/(2*jnp.where(e>0,e,1.)*momentum)
    valid=jnp.isfinite(e)&jnp.isfinite(w)&jnp.isfinite(q)&jnp.isfinite(m)&jnp.isfinite(ml)
    valid &= (e>0)&(w>0)&(m>0)&(ml>=0)&(ep>ml)
    return jnp.where(valid,ep,jnp.nan),jnp.where(valid,cosine,jnp.nan)


def outgoing_density(parameters,energy,eprime,cosine,*,current,probe,hit,
                     constants=p33.Constants(),running_gamma='Paschos',turn_on_pauli=False,
                     scattering_centers=1):
    """d²sigma/(dEprime dcosine), GeV^-3; divide by 2pi for per sr.

    The pprime=0 singular mapping is excluded. Finite points with no physical
    WQ2 image are zeros; malformed input and the native P33 NaN region stay
    distinct. This is a stationary target projection, not a nuclear fold.
    """
    _selectors(current,probe,hit,scattering_centers)
    e,ep,c=map(jnp.asarray,(energy,eprime,cosine));m=constants.proton_mass if hit==2212 else constants.neutron_mass
    ml=LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    valid=_valid(parameters,constants,e)&jnp.isfinite(ep)&(ep>=0)&jnp.isfinite(c)&(jnp.abs(c)<=1)&(ep!=ml)
    w,q,jac=to_wq2(e,ep,c,nucleon_mass=m,final_mass=ml)
    mapped=valid&(ep>ml)&jnp.isfinite(w)&jnp.isfinite(q)&(q>=0)
    result=p33.density(parameters,jnp.where(mapped,e,5.),jnp.where(mapped,w,1.233),jnp.where(mapped,q,.2),
        current=current,probe=probe,hit=hit,constants=constants,running_gamma=running_gamma,
        turn_on_pauli=turn_on_pauli,scattering_centers=scattering_centers)
    value=jnp.where(mapped,result.value*jnp.where(mapped,jac,1.),0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value),Status.UNQUALIFIED,
        jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return p33.Result(jnp.where(valid,value,jnp.nan),status,Status.UNQUALIFIED,jnp.asarray(jnp.nan))


def _pauli_cuts(w,m,pion,kf):
    # q*=PPiStar(W), |q|=sqrt(Q2+[(W²-M²-Q2)/(2W)]²).
    # Invert |q|=2kf±q* without squaring away the nonnegative RHS.
    rad=(w*w-(m+pion)**2)*(w*w-(m-pion)**2)
    k=jnp.sqrt(jnp.where(rad>0,rad,1.))/(2*w)
    rhs=jnp.stack((2*kf-k,2*kf+k),axis=-1)
    cuts=-(w*w+m*m)[...,None]+2*w[...,None]*jnp.sqrt(m*m+rhs*rhs)
    return cuts,(rad>0)[...,None]&(rhs>=0)&(cuts>=0)


def q2_boundary_w(energy,q2,*,nucleon_mass,final_mass):
    """Lepton angular-boundary W at fixed Q², from the unsquared energy bound.

    Eprime_min=(Q²+ml²)/(4E)+E ml²/(Q²+ml²). The same W root describes
    the upper or lower Q² boundary depending on the massive kinematic branch.
    It is a numerical partition, never an additional support veto.
    """
    e,q,m,ml=map(jnp.asarray,(energy,q2,nucleon_mass,final_mass))
    den=q+ml*ml;ep=den/(4*e)+e*ml*ml/jnp.where(den>0,den,1.)
    w2=m*m+2*m*(e-ep)-q
    return jnp.where((den>0)&(w2>0),jnp.sqrt(jnp.where(w2>0,w2,1.)),0.)


def supported_box(parameters,energy,*,w_bounds,q2_bounds,current,probe,hit,
                  constants=p33.Constants(),running_gamma='Paschos',turn_on_pauli=False,
                  scattering_centers=1,w_order=32,q_order=32):
    """Integral in a user-declared W/Q² box, GeV^-2, with native support.

    The box must start at or above the charged-pion threshold. This explicit
    restriction is never applied to, or labelled as, the full native total.
    Rules split at the resonance and optional Pauli interfaces. All raw
    derivatives and quadrature errors remain unqualified absent receipts.
    """
    _selectors(current,probe,hit,scattering_centers)
    if type(turn_on_pauli) is not bool or not isinstance(running_gamma,str):raise TypeError('Static width/Pauli selectors required')
    if type(w_order) is not int or type(q_order) is not int or min(w_order,q_order)<2:raise ValueError('Static orders >=2 required')
    e=jnp.asarray(energy);lo,hi=map(jnp.asarray,w_bounds);ql,qh=map(jnp.asarray,q2_bounds);c=constants
    m=c.proton_mass if hit==2212 else c.neutron_mass;ml=LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    valid=_valid(parameters,c,e)&jnp.isfinite(lo)&jnp.isfinite(hi)&jnp.isfinite(ql)&jnp.isfinite(qh)
    valid &= (lo>=m+c.pion_mass)&(hi>=lo)&(ql>=0)&(qh>=ql)
    se=jnp.where(valid,e,5.);root=jnp.sqrt(m*m+2*m*se)
    lower=jnp.maximum(lo,c.neutron_mass+c.photon_test+c.small_number)
    upper=jnp.minimum(hi,root-ml-c.small_number)
    threshold=jnp.maximum(0.,(((c.proton_mass+c.neutron_mass)/2+c.photon_test+ml)**2-m*m)/(2*m))
    active=valid&(e>threshold)&(upper>lower)&(qh>ql)
    lower=jnp.where(active,lower,1.2);upper=jnp.where(active,upper,1.2)
    qsurfaces=jnp.stack((jnp.maximum(ql,c.q2_min),qh))
    crossings=q2_boundary_w(se,qsurfaces,nucleon_mass=m,final_mass=ml)
    edges=continuous_panels(lower,upper,crossings,jnp.array([c.resonance_mass]))
    x,weights=np.polynomial.legendre.leggauss(w_order);u=jnp.asarray((x+1)/2)
    width=edges[1:]-edges[:-1];w=edges[:-1,None]+width[:,None]*u
    wweight=width[:,None]*jnp.asarray(weights/2)
    qlow,qhigh,allowed=weak_q2_limits(jnp.where(active,se,5.),m,w,ml,q2_min=c.q2_min)
    qlow=jnp.maximum(qlow,ql);qhigh=jnp.minimum(qhigh,qh)
    point=active&(width[:,None]>0)&allowed&(qhigh>qlow)
    qlow=jnp.where(point,qlow,1.);qhigh=jnp.where(point,qhigh,1.)
    qlow,qhigh=jax.lax.optimization_barrier((qlow,qhigh))
    cuts,present=_pauli_cuts(w,m,c.pion_mass,c.fermi_momentum)
    present=present&turn_on_pauli&(cuts>qlow[...,None])&(cuts<qhigh[...,None])
    cuts=jnp.where(present,cuts,qlow[...,None])
    qe=jax.lax.optimization_barrier(jnp.sort(jnp.concatenate((qlow[...,None],cuts,qhigh[...,None]),axis=-1),axis=-1))
    q0,q1=qe[...,:-1],qe[...,1:];positive=q1>q0
    logwidth=jnp.log(jnp.where(positive,q1/q0,1.))
    xq,wq=np.polynomial.legendre.leggauss(q_order);uq=jnp.asarray((xq+1)/2)
    q=q0[...,None]*jnp.exp(logwidth[...,None]*uq)
    selected=point[...,None,None]&positive[...,None]
    value=p33.raw(parameters,jnp.where(selected,se,5.),jnp.where(selected,w[...,None,None],1.233),
        jnp.where(selected,q,.2),nucleon_mass=m,constants=c,running_gamma=running_gamma,turn_on_pauli=turn_on_pauli)
    measure=wweight[...,None,None]*q*logwidth[...,None]*jnp.asarray(wq/2)
    total=jnp.sum(value*measure)*scattering_centers
    total=jnp.where(active,total,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(total),Status.UNQUALIFIED,
        jnp.where(total==0,Status.PHYSICAL_ZERO,Status.OK)))
    return p33.Result(jnp.where(valid,total,jnp.nan),status,Status.UNQUALIFIED,jnp.asarray(jnp.nan))


def native_total(*args,**kwargs):
    """The generic native total is outside the finite supported-box contract."""
    raise NotImplementedError('P33 has native-valid NaN-density states below the charged-pion threshold; no full native total is qualified')
