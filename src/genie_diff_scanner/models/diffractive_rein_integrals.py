"""Deterministic positive-pion-energy chart for current-state Rein diffraction.

Raw fixed rules are not convergence certificates. This is not native DFRXSec's
history-dependent numerical execution. The ordinary profile explicitly excludes
large t caps whose negative-pion-energy native branch requires another chart.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Current,Status
from genie_diff_scanner.models import diffractive_rein as m
from genie_diff_scanner.models.inelastic_phase_space import positive_sqrt,dis_limits

class ReducedNodes(NamedTuple):
    qlo:object
    qhi:object
    nu:object
    t:object
    pion_energy:object
    weights:object
    valid:object
    supported:object
    gradient_status:object

class Nodes(NamedTuple):
    x:object
    y:object
    t:object
    weights:object
    valid:object
    supported:object
    gradient_status:object


def _edges(values):
    ordered=jnp.sort(jnp.asarray(values),stable=True)
    def follow(previous,current):
        edge=jnp.where(current==previous,previous,current)
        return edge,edge
    return jax.lax.scan(follow,ordered[0],ordered)[1]


def _rule(order):
    if type(order) is not int or order<2:raise ValueError('Numerical Gaussian order must be integer >=2')
    z,w=np.polynomial.legendre.leggauss(order)
    return jnp.asarray((z+1)/2),jnp.asarray(w/2)


def _q_limits(e,nu,ml,mass,epsilon,phase):
    final=e-nu;k=positive_sqrt(final*final-ml*ml)
    wl,wh,_,_,_=dis_limits(e,mass,ml,phase.neutron_mass+phase.pion_mass,current=Current.CC,constants=phase)
    lo=jnp.maximum(phase.weak_q2_min,jnp.maximum(2*e*(final-k)-ml*ml,jnp.maximum(2*mass*nu*epsilon,mass*mass+2*mass*nu-wh*wh)))
    hi=jnp.minimum(2*e*(final+k)-ml*ml,jnp.minimum(2*mass*nu*(1-epsilon),mass*mass+2*mass*nu-wl*wl))
    return lo,hi


def _q_cap(t,nu,lo,hi,mass,mpi):
    """Monotone tmin inverse with explicit empty/full endpoint gating."""
    nonempty=hi>lo
    safe_lo=jnp.where(nonempty,lo,1e-4);safe_hi=jnp.where(nonempty,hi,2e-4)
    lower=m.t_lower(safe_lo,nu,mass,mpi);upper=m.t_lower(safe_hi,nu,mass,mpi)
    epi=nu-t/(2*mass)
    p=positive_sqrt(epi*epi-mpi*mpi);recoil=positive_sqrt(t+t*t/(4*mass*mass))
    inverse=(p+recoil)**2-nu*nu
    root=jnp.where(t>=upper,hi,jnp.where(t<=lower,lo,jnp.clip(inverse,lo,hi)))
    return jnp.where(nonempty&jnp.isfinite(lower)&jnp.isfinite(upper),root,lo)


def reduced_nodes(parameters,energy,*,mass,lepton_mass,current,table,constants,phase_constants,
                  shared_tmax=True,t_order=12,p_order=12,t_panels=4):
    """Live t/Ppi/Q2 chart; returned weights include dx dy dt Jacobian.

    `shared_tmax=True` explicitly binds the common XML DFR-t-max to both the
    phase service and integrator. Otherwise require integrator::DFR-t-max as
    a fourth independent coordinate; exact equal caps have undefined partials.
    """
    if type(shared_tmax) is not bool:raise TypeError('Shared tmax is an explicit static binding')
    required=set(m.PARAMETER_KEYS)|(set() if shared_tmax else {'integrator::DFR-t-max'})
    if set(parameters)!=required:raise ValueError('Supply all controls for the selected tmax binding')
    if current not in ('CC','NC'):raise NotImplementedError('Only weak CC/NC supported')
    if table is None:raise ValueError('Nodes require an explicit pion table')
    if type(t_panels) is not int or t_panels<1:raise ValueError('Positive integer t_panels required')
    zt,wt=_rule(t_order);zp,wp=_rule(p_order)
    e,ml,mass=map(jnp.asarray,(energy,lepton_mass,mass));c=constants;pc=phase_constants;eps=pc.small_number
    phase=parameters['phase::DFR-t-max'];integrator=phase if shared_tmax else parameters['integrator::DFR-t-max'];cap=jnp.minimum(phase,integrator)
    pp={k:parameters[k] for k in m.PARAMETER_KEYS}
    probe=m.density(pp,e,.1,.4,.1,mass=mass,lepton_mass=ml,current=current,table=table,constants=c,phase_constants=pc)
    valid=(probe.value_status!=Status.INVALID_INPUT)&jnp.isfinite(integrator)&(integrator>0)
    mpi=c.pion_mass if current=='CC' else c.neutral_pion_mass
    # nu>=charged mpi+eps E in native DFRXSec; cap<4 M mpi prevents
    # reaching Epi<-mpi. The omitted |Epi|<=mpi region is exactly zero.
    supported_profile=cap<4*mass*mpi
    se=jnp.where(valid&(e>0),e,3.);sm=jnp.where(valid,mass,1.);sl=jnp.where(valid,ml,0.)
    nlo=c.pion_mass+eps*se;nhi=se-sl-eps*se
    upper=jnp.maximum(eps,jnp.minimum(cap,2*sm*(nhi-mpi)))
    t_split=jnp.clip(2*sm*(nlo-mpi),eps,upper)
    cuts=_edges(jnp.concatenate((jnp.array([eps,upper,t_split]),eps+(upper-eps)*jnp.linspace(0.,1.,t_panels+1))))
    tt=(cuts[:-1,None]+(cuts[1:]-cuts[:-1])[:,None]*zt).reshape(-1)
    tw=((cuts[1:]-cuts[:-1])[:,None]*wt).reshape(-1)
    peaks=10**(table.log10_min+table.log10_step*jnp.arange(59))
    def at_t(t):
        elo=jnp.maximum(mpi,nlo-t/(2*sm));ehi=jnp.maximum(elo,nhi-t/(2*sm))
        plo=positive_sqrt(elo*elo-mpi*mpi);phi=positive_sqrt(ehi*ehi-mpi*mpi)
        pe=_edges(jnp.concatenate((jnp.array([plo,phi]),jnp.clip(peaks,plo,phi))))
        p=(pe[:-1,None]+(pe[1:]-pe[:-1])[:,None]*zp).reshape(-1)
        pw=((pe[1:]-pe[:-1])[:,None]*wp).reshape(-1)
        epi=jnp.sqrt(mpi*mpi+p*p);nu=epi+t/(2*sm)
        qlo,qhi=_q_limits(se,nu,sl,sm,eps,pc);qhi=_q_cap(t,nu,qlo,qhi,sm,mpi)
        qhi=jnp.maximum(qlo,qhi)
        weight=pw*p/(2*sm*se*nu*epi)
        return qlo,qhi,nu,jnp.broadcast_to(t,nu.shape),epi,weight
    qlo,qhi,nu,ts,epi,weights=jax.vmap(at_t)(tt);weights*=tw[:,None]
    _,_,_,_,above=dis_limits(se,sm,sl,pc.neutron_mass+pc.pion_mass,current=Current.CC,constants=pc)
    nonempty=(e>0)&above&(nhi>nlo)&(cap>eps)
    weights=jnp.where(nonempty,weights,0.)
    gstatus=jnp.asarray(Status.UNQUALIFIED)  # Raw rules have no general geometry-derivative certificate.
    threshold=jnp.maximum(0.,((.5*(pc.proton_mass+pc.neutron_mass)+pc.pion_mass+ml)**2-mass*mass)/(2*mass))
    gstatus=jnp.where(valid&((e==threshold)|(cap==eps)),Status.UNDEFINED_DERIVATIVE,gstatus)
    if not shared_tmax:gstatus=jnp.where(valid&(phase==integrator),Status.UNDEFINED_DERIVATIVE,gstatus)
    return ReducedNodes(qlo.reshape(-1),qhi.reshape(-1),nu.reshape(-1),ts.reshape(-1),epi.reshape(-1),weights.reshape(-1),valid,supported_profile,gstatus)


def nodes(parameters,energy,*,mass,lepton_mass,current,table,constants,phase_constants,q_order=12,**rule):
    """Explicit three-dimensional diagnostic nodes; total uses exact Q² contraction."""
    nd=reduced_nodes(parameters,energy,mass=mass,lepton_mass=lepton_mass,current=current,table=table,constants=constants,phase_constants=phase_constants,**rule)
    z,w=_rule(q_order);width=jnp.maximum(0.,jax.lax.optimization_barrier(nd.qhi)-jax.lax.optimization_barrier(nd.qlo))
    q=nd.qlo[:,None]+width[:,None]*z
    xx=q/(2*mass*nd.nu[:,None]);yy=jnp.broadcast_to(nd.nu[:,None]/jnp.where(energy>0,energy,1.),q.shape)
    tt=jnp.broadcast_to(nd.t[:,None],q.shape);weights=nd.weights[:,None]*width[:,None]*w
    return Nodes(xx.reshape(-1),yy.reshape(-1),tt.reshape(-1),weights.reshape(-1),nd.valid,nd.supported,nd.gradient_status)


def quadrature_integral(parameters,energy,*,mass,lepton_mass,current,table,constants,phase_constants,**rule):
    if table is None:return m.Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    nd=nodes(parameters,energy,mass=mass,lepton_mass=lepton_mass,current=current,table=table,constants=constants,phase_constants=phase_constants,**rule)
    pp={k:parameters[k] for k in m.PARAMETER_KEYS};active=nd.weights>0
    density=m.density(pp,energy,jnp.where(active,nd.x,.1),jnp.where(active,nd.y,.4),jnp.where(active,nd.t,.1),mass=mass,lepton_mass=lepton_mass,current=current,table=table,constants=constants,phase_constants=phase_constants)
    value=jnp.sum(jnp.where(active,nd.weights*density.value,0.))
    status=jnp.where(~nd.valid,Status.INVALID_INPUT,jnp.where(~nd.supported|~jnp.isfinite(value)|jnp.any(active&(density.value_status>1)),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    grad=jnp.where(status>1,status,nd.gradient_status)
    return m.Result(jnp.where(nd.valid&nd.supported,value,jnp.nan),status,grad,jnp.nan)


def axial_q2_integral(ma,qlo,qhi):
    """Exact integral of [Ma²/(Ma²+Q²)]² over live Q² limits."""
    ma2=jnp.asarray(ma)**2
    width=jnp.maximum(0.,jax.lax.optimization_barrier(qhi)-jax.lax.optimization_barrier(qlo))
    return ma2*ma2*width/((ma2+qlo)*(ma2+qhi))


def integral(parameters,energy,*,mass,lepton_mass,current,table,constants,phase_constants,**rule):
    """Full current-state integral with exact axial-propagator Q² contraction.

    All Q² limits remain live; no parameter is frozen and no numerical Q²
    order is required. The remaining t/P rule still needs explicit refinement.
    """
    if table is None:return m.Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    nd=reduced_nodes(parameters,energy,mass=mass,lepton_mass=lepton_mass,current=current,table=table,constants=constants,phase_constants=phase_constants,**rule)
    active=(nd.weights>0)&(nd.qhi>nd.qlo)
    ma=jnp.where(nd.valid,parameters['DFR-Ma'],1.);beta=jnp.where(active,parameters['DFR-Beta'],1.)
    epi=jnp.where(active,nd.pion_energy,1.);t=jnp.where(active,nd.t,.1);nu=jnp.where(active,nd.nu,1.);e=jnp.where(energy>0,energy,1.)
    qlo=jnp.where(active,nd.qlo,.1);qhi=jnp.where(active,nd.qhi,.1)
    c=constants;sig=m.pion_total(epi,table,c,current=current)
    raw=c.gf**2*mass/(16*jnp.pi**3)*e*(.93*c.pion_mass)**2*(1-nu/e)*sig*sig*jnp.exp(-beta*t)*axial_q2_integral(ma,qlo,qhi)
    if current=='NC':raw *= .5
    value=jnp.sum(jnp.where(active,nd.weights*raw,0.))
    status=jnp.where(~nd.valid,Status.INVALID_INPUT,jnp.where(~nd.supported|~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    grad=jnp.where(status>1,status,nd.gradient_status)
    return m.Result(jnp.where(nd.valid&nd.supported,value,jnp.nan),status,grad,jnp.nan)
