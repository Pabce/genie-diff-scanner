"""Developing native Kovalenko exclusive-charm QEL density.

All six optional owning XML controls are explicit. The density integrates
native x*f valence PDFs directly, retaining the fixed .999 upper bound and
the unusual absence of a Q²/angular veto beyond the hit-rest threshold.
The bounded native numerical profile rejects requests needing >2 QAG panels.
"""
import jax.numpy as jnp
from . import bounded_qag31
from .dis_structure import pdf_values,PDF_KEYS
from ..core.contracts import Prediction,Status,Target,Current

KEYS=('Scale-LambdaP','Scale-SigmaP','Scale-SigmaPP','Res-DeltaM-Lambda','Res-DeltaM-Sigma','Mo')
CHANNELS={4122:(2112,'Scale-LambdaP','Res-DeltaM-Lambda'),4212:(2112,'Scale-SigmaP','Res-DeltaM-Sigma'),4222:(2212,'Scale-SigmaPP','Res-DeltaM-Sigma')}


def xi_bar(q2,mass,energy_transfer,mo):
    q,m,v,o=map(jnp.asarray,(q2,mass,energy_transfer,mo));o2=o*o
    xi=(q/m)/(v+jnp.sqrt(v*v+q))
    return xi*(1+(1+o2/(q+o2))*o2/q)


def pdf_integral(grid,parameters,q2,*,hit_pdg,hit_mass,resonance_mass,charm_pdg,pdf_model='GRV98LO'):
    if charm_pdg not in CHANNELS or hit_pdg not in (2212,2112):raise NotImplementedError('Explicit charmed-baryon/nucleon channel required')
    if pdf_model not in ('GRV98LO','BYPDF'):raise NotImplementedError('Explicit implemented PDF child required')
    if set(parameters)!={'charm','pdf'} or set(parameters['charm'])!=set(KEYS):raise ValueError('Exact owning charm controls required')
    if set(parameters['pdf'])!=set(PDF_KEYS if pdf_model=='BYPDF' else ()):raise ValueError('Exact PDF consumer controls required')
    p=parameters['charm'];delta=p[CHANNELS[charm_pdg][2]]
    vplus=((resonance_mass+delta)**2-hit_mass**2+q2)/(2*hit_mass)
    lower=xi_bar(q2,hit_mass,vplus,p['Mo']);lookup=jnp.maximum(.3,q2)
    def integrand(x):
        active=(x>=0)&(x<=1);safe=jnp.where(active,x,.5)
        values=pdf_values(grid,parameters['pdf'],safe,lookup,pdf_model)
        return jnp.where(active,values[1 if hit_pdg==2212 else 0],0.)
    return bounded_qag31.two_panel(integrand,lower,.999,absolute_tolerance=1.,relative_tolerance=1e-4)


def prediction(grid,parameters,energy,q2,*,target,hit_pdg,probe_pdg,current,charm_pdg,
               hit_mass,resonance_mass,lepton_mass,gf,pdf_model='GRV98LO',assume_free_nucleon=False):
    if not isinstance(target,Target):raise TypeError('Explicit target required')
    if probe_pdg not in (-16,-14,-12,12,14,16) or current not in (Current.CC,Current.NC):raise NotImplementedError('Explicit weak neutrino branch required')
    if charm_pdg not in CHANNELS or hit_pdg not in (2212,2112):raise NotImplementedError('Explicit native charm channel required')
    if type(assume_free_nucleon) is not bool:raise TypeError('Free-nucleon bit is discrete')
    p=parameters['charm'];e,q,m,mr,ml=map(jnp.asarray,(energy,q2,hit_mass,resonance_mass,lepton_mass))
    valid=jnp.isfinite(e)&(e>0)&jnp.isfinite(q)&jnp.isfinite(m)&(m>0)&jnp.isfinite(mr)&(mr>0)&jnp.isfinite(ml)&(ml>=0)&jnp.isfinite(gf)&(gf>0)
    for group in parameters.values():
        for value in group.values():valid &= jnp.isfinite(value)
    if pdf_model=='BYPDF':valid &= parameters['pdf']['PDF-Q2min']>0
    qs=jnp.where(valid&(q>0),q,.2)
    dr=pdf_integral(grid,parameters,qs,hit_pdg=hit_pdg,hit_mass=m,resonance_mass=mr,charm_pdg=charm_pdg,pdf_model=pdf_model)
    v=(mr*mr-m*m+qs)/(2*m);xi=xi_bar(qs,m,v,p['Mo'])
    factor=gf*gf/(2*jnp.pi)*p[CHANNELS[charm_pdg][1]]*(1-v/e+qs/(4*e*e)+qs/(2*m*e*xi))*jnp.sqrt(v*v+qs)/(v*xi)
    centers=(target.Z if hit_pdg==2212 else target.A-target.Z) if target.kind=='nucleus' else 0
    factor*=1 if assume_free_nucleon else centers
    value=factor*dr.value
    above=e>((mr+ml)**2-m*m)/(2*m);process=hit_pdg==CHANNELS[charm_pdg][0]
    zero=~above|~jnp.asarray(process);value=jnp.where(zero,0.,value)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where(zero,Status.PHYSICAL_ZERO,
        jnp.where(q<=0,Status.UNSUPPORTED,jnp.where(~dr.defined,Status.NONCONVERGED,
        jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK))))))
    gradient=jnp.where(status<=Status.PHYSICAL_ZERO,jnp.where(dr.derivative_branch_defined,Status.UNQUALIFIED,Status.UNDEFINED_DERIVATIVE),status)
    return Prediction(jnp.where(valid&(zero|(q>0)),value,jnp.nan)[None],status[None],gradient[None],jnp.where(zero,0.,jnp.abs(factor)*dr.estimated_error)[None])
