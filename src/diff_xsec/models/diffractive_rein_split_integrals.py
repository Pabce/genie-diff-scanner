"""Current-state DFR integral with live numerical cuts at support crossings.

All polynomial roots are extra quadrature cuts, never additional physical
vetoes. The original current-state support is evaluated independently. This
raw fixed-rule development profile has no global derivative certificate.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from diff_xsec.core.contracts import Current,Status
from . import diffractive_rein as m,diffractive_rein_integrals as base,mec_map_roots as roots
from .inelastic_phase_space import positive_sqrt,dis_limits

class PanelNodes(NamedTuple):
    reduced:base.ReducedNodes
    roots_regular:object


def _poly_roots(coefficients,lo,hi):
    coefficients=jnp.asarray(coefficients)
    nonzero=jnp.any(coefficients!=0)
    safe=jnp.where(nonzero,coefficients,jnp.array([1.]+[0.]*(coefficients.size-1)))
    r=roots.real_roots(safe,lo,hi)
    return r.roots,jnp.where(nonzero,r.regular,True)


def _linear_q_curves(e,ml,mass,epsilon,phase):
    wl,wh,_,_,_=dis_limits(e,mass,ml,phase.neutron_mass+phase.pion_mass,current=Current.CC,constants=phase)
    return jnp.array([[0.,phase.weak_q2_min],[2*mass*epsilon,0.],[2*mass,mass*mass-wh*wh],[2*mass*(1-epsilon),0.],[2*mass,mass*mass-wl*wl]])


def _lepton_polynomial(a,b,e,ml):
    # G(q,nu)=q²+(2ml²-4E²+4E nu)q+ml⁴+4E nu ml².
    ml2=ml*ml
    return jnp.array([b*b+2*ml2*b+ml2*ml2-4*e*e*b,
                      2*a*b+2*ml2*a-4*e*e*a+4*e*b+4*e*ml2,
                      a*a+4*e*a])


def _t_polynomial(a,b,t,mass,mpi):
    # Native t-root equation F(q,nu)=0, after q=a*nu+b.
    pi2=mpi*mpi
    return jnp.array([t*t-b*t*t/(mass*mass)+2*t*(pi2-b)+(pi2+b)**2,
                      2*t*t/mass-a*t*t/(mass*mass)+2*t*(-a+(pi2+b)/mass)+2*a*(pi2+b),
                      -4*t+2*t*a/mass+a*a])


def _resultant(t,e,mass,ml,mpi):
    # F-G=A(nu)q+B(nu). Eliminate q without dividing by A, retaining
    # A=B=0 as possible redundant panel roots.
    a=jnp.array([-t*t/(mass*mass)-2*t+2*mpi*mpi-2*ml*ml+4*e*e,2*t/mass-4*e])
    b=jnp.array([t*t+2*t*mpi*mpi+mpi**4-ml**4,2*t*t/mass+2*t*mpi*mpi/mass-4*e*ml*ml,-4*t])
    gq=jnp.array([2*ml*ml-4*e*e,4*e]);g0=jnp.array([ml**4,4*e*ml*ml])
    return jnp.convolve(b,b)-jnp.convolve(jnp.convolve(gq,b),a)+jnp.pad(jnp.convolve(g0,jnp.convolve(a,a)),(0,1))



def minimum_recoil_t(energy,mass,cluster_mass):
    """Forward two-body lower |t| for nu+N -> (lepton+pion)+N.

    The pair's minimum invariant mass is ml+mpi. This is a numerical
    support-onset cut only; the original native guard remains authoritative.
    """
    s=mass*mass+2*mass*energy;root=positive_sqrt(s)
    initial=(s-mass*mass)/(2*root)
    final=(s+cluster_mass*cluster_mass-mass*mass)/(2*root)
    momentum=positive_sqrt(final*final-cluster_mass*cluster_mass)
    return 2*initial*(final-momentum)-cluster_mass*cluster_mass


def reduced_nodes(parameters,energy,*,mass,lepton_mass,current,table,constants,phase_constants,
                  shared_tmax=True,t_order=16,p_order=16,t_panels=4):
    if type(shared_tmax) is not bool:raise TypeError('Explicit shared tmax binding required')
    required=set(m.PARAMETER_KEYS)|(set() if shared_tmax else {'integrator::DFR-t-max'})
    if set(parameters)!=required:raise ValueError('Complete selected DFR parameter closure required')
    if current not in ('CC','NC'):raise NotImplementedError('Only weak CC/NC supported')
    if table is None:raise ValueError('Explicit pion table required')
    if type(t_panels) is not int or t_panels<1:raise ValueError('Positive integer t_panels required')
    e,ml,mass=map(jnp.asarray,(energy,lepton_mass,mass));c=constants;pc=phase_constants;eps=pc.small_number
    zt,wt=base._rule(t_order);zp,wp=base._rule(p_order)
    phase=parameters['phase::DFR-t-max'];ic=phase if shared_tmax else parameters['integrator::DFR-t-max'];cap=jnp.minimum(phase,ic)
    pp={k:parameters[k] for k in m.PARAMETER_KEYS};probe=m.density(pp,e,.1,.4,.1,mass=mass,lepton_mass=ml,current=current,table=table,constants=c,phase_constants=pc)
    valid=(probe.value_status!=Status.INVALID_INPUT)&jnp.isfinite(ic)&(ic>0);mpi=c.pion_mass if current=='CC' else c.neutral_pion_mass
    supported_profile=cap<4*mass*mpi;se=jnp.where(valid&(e>0),e,3.);sm=jnp.where(valid,mass,1.);sl=jnp.where(valid,ml,0.)
    nlo=c.pion_mass+eps*se;nhi=se-sl-eps*se;safe_nhi=jnp.maximum(nhi,nlo+1.)
    # The root bracket must retain its physical upper limit when nonempty.
    root_hi=jnp.where(nhi>nlo,nhi,safe_nhi)
    upper=jnp.maximum(eps,jnp.minimum(cap,2*sm*(nhi-mpi)));tsplit=jnp.clip(2*sm*(nlo-mpi),eps,upper)
    onset=jnp.clip(minimum_recoil_t(se,sm,sl+mpi),eps,upper)
    te=base._edges(jnp.concatenate((jnp.array([eps,upper,onset,tsplit]),eps+(upper-eps)*jnp.linspace(0.,1.,t_panels+1))))
    tt=(te[:-1,None]+jnp.diff(te)[:,None]*zt**2).reshape(-1);tw=(jnp.diff(te)[:,None]*(2*zt*wt)).reshape(-1)
    curves=_linear_q_curves(se,sl,sm,eps,pc)
    groots,greg=jax.vmap(lambda ab:_poly_roots(_lepton_polynomial(*ab,se,sl),nlo,root_hi))(curves)
    cross=[]
    for i in range(5):
        for j in range(i):
            a,b=curves[i]-curves[j];r=-b/jnp.where(a!=0,a,1.)
            cross.append(jnp.where((a!=0)&(r>nlo)&(r<root_hi),r,nlo))
    static_roots=jnp.concatenate((groots.reshape(-1),jnp.asarray(cross)))
    peaks=10**(table.log10_min+table.log10_step*jnp.arange(59))
    def at_t(t):
        elo=jnp.maximum(mpi,nlo-t/(2*sm));ehi=jnp.maximum(elo,nhi-t/(2*sm));plo=positive_sqrt(elo*elo-mpi*mpi);phi=positive_sqrt(ehi*ehi-mpi*mpi)
        froots,freg=jax.vmap(lambda ab:_poly_roots(_t_polynomial(*ab,t,sm,mpi),nlo,root_hi))(curves)
        rroots,rreg=_poly_roots(_resultant(t,se,sm,sl,mpi),nlo,root_hi)
        nu_roots=jnp.concatenate((static_roots,froots.reshape(-1),rroots));ep_roots=nu_roots-t/(2*sm)
        p_roots=positive_sqrt(ep_roots*ep_roots-mpi*mpi);p_roots=jnp.where(ep_roots>=mpi,p_roots,plo)
        pe=base._edges(jnp.concatenate((jnp.array([plo,phi]),jnp.clip(peaks,plo,phi),jnp.clip(p_roots,plo,phi))))
        p=(pe[:-1,None]+jnp.diff(pe)[:,None]*zp).reshape(-1);pw=(jnp.diff(pe)[:,None]*wp).reshape(-1)
        epi=jnp.sqrt(mpi*mpi+p*p);nu=epi+t/(2*sm);qlo,qhi=base._q_limits(se,nu,sl,sm,eps,pc);qhi=base._q_cap(t,nu,qlo,qhi,sm,mpi);qhi=jnp.maximum(qlo,qhi)
        return qlo,qhi,nu,jnp.broadcast_to(t,nu.shape),epi,pw*p/(2*sm*se*nu*epi),jnp.all(greg)&jnp.all(freg)&rreg
    qlo,qhi,nu,ts,epi,weight,regular=jax.vmap(at_t)(tt);weight*=tw[:,None]
    _,_,_,_,above=dis_limits(se,sm,sl,pc.neutron_mass+pc.pion_mass,current=Current.CC,constants=pc)
    nonempty=(e>0)&above&(nhi>nlo)&(cap>eps);weight=jnp.where(nonempty,weight,0.)
    grad=jnp.asarray(Status.UNQUALIFIED);threshold=jnp.maximum(0.,((.5*(pc.proton_mass+pc.neutron_mass)+pc.pion_mass+ml)**2-mass*mass)/(2*mass))
    grad=jnp.where(valid&((e==threshold)|(cap==eps)),Status.UNDEFINED_DERIVATIVE,grad)
    if not shared_tmax:grad=jnp.where(valid&(phase==ic),Status.UNDEFINED_DERIVATIVE,grad)
    reduced=base.ReducedNodes(qlo.reshape(-1),qhi.reshape(-1),nu.reshape(-1),ts.reshape(-1),epi.reshape(-1),weight.reshape(-1),valid,supported_profile,grad)
    # Unused zero-width t panels never govern acceptance of active roots.
    root_ok=jnp.all(jnp.where(tw>0,regular,True))
    return PanelNodes(reduced,root_ok)


def integral(parameters,energy,*,mass,lepton_mass,current,table,constants,phase_constants,**rule):
    if table is None:return m.Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    panel=reduced_nodes(parameters,energy,mass=mass,lepton_mass=lepton_mass,current=current,table=table,constants=constants,phase_constants=phase_constants,**rule);nd=panel.reduced
    active=(nd.weights>0)&(nd.qhi>nd.qlo);ma=jnp.where(nd.valid,parameters['DFR-Ma'],1.);beta=jnp.where(active,parameters['DFR-Beta'],1.)
    epi=jnp.where(active,nd.pion_energy,1.);t=jnp.where(active,nd.t,.1);nu=jnp.where(active,nd.nu,1.);e=jnp.where(energy>0,energy,1.)
    qlo=jnp.where(active,nd.qlo,.1);qhi=jnp.where(active,nd.qhi,.1);c=constants;sig=m.pion_total(epi,table,c,current=current)
    raw=c.gf**2*mass/(16*jnp.pi**3)*e*(.93*c.pion_mass)**2*(1-nu/e)*sig*sig*jnp.exp(-beta*t)*base.axial_q2_integral(ma,qlo,qhi)
    if current=='NC':raw *= .5
    value=jnp.sum(jnp.where(active,nd.weights*raw,0.));status=jnp.where(~nd.valid,Status.INVALID_INPUT,jnp.where(~nd.supported|~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    return m.Result(jnp.where(nd.valid&nd.supported,value,jnp.nan),status,jnp.where(status>1,status,nd.gradient_status),jnp.nan)
