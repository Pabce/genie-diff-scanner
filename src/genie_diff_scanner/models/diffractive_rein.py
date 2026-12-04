"""Rein free-proton diffraction at current, preupdated x/y/t kinematics.

This pure profile has no native state history. It preserves the native
current-state W/Q2/t guard and pion table, including its Epi-squared convention.
It does not claim the history-dependent native DFRXSec integral as its oracle.
"""
from typing import NamedTuple
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Current, Status
from genie_diff_scanner.models.inelastic_phase_space import dis_limits, positive_sqrt

PARAMETER_KEYS=('DFR-Ma','DFR-Beta','phase::DFR-t-max')
EM_FLOOR='phase::EM-Q2-min'

class Constants(NamedTuple):
    gf: object
    proton_mass: object
    pion_mass: object
    neutral_pion_mass: object
    millibarn: object

class PionTable(NamedTuple):
    total: object
    log10_min: object
    log10_step: object
    low_momentum_scale: object

class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object
    numerical_error: object


def pion_total(energy,table,constants,*,current):
    """Native log-P table, with charged/neutral pion mass and endpoint jumps."""
    mpi=constants.pion_mass if current=='CC' else constants.neutral_pion_mass
    p2=jnp.asarray(energy)**2-mpi**2
    momentum=jnp.sqrt(jnp.where(p2>0,p2,1.));logp=jnp.log10(momentum)
    u=(logp-table.log10_min)/table.log10_step;n=jnp.trunc(u).astype(jnp.int32)+1
    i=jnp.clip(n,1,59);values=jnp.asarray(table.total)
    f=(logp-(table.log10_min+(i-1)*table.log10_step))/table.log10_step
    mid=values[i-1]+f*(values[i]-values[i-1])
    value=jnp.where(logp<table.log10_min,momentum/table.low_momentum_scale*values[0],jnp.where(n>58,values[59],mid))
    return jnp.where(p2>0,value*constants.millibarn,0.)


def t_lower(q2,nu,mass,pion_mass):
    """Native TLim lower root; the upper physical root is not a native cut.

    Retain the expanded native arithmetic for point parity. The safe radicand
    only prevents inactive-domain AD singularities; invalid roots return NaN.
    """
    q,n,m,p=map(jnp.asarray,(q2,nu,mass,pion_mass));nq=n*n+q;r=n/m
    term=p*p-q-2*n*n
    a1=1+2*r+r*r-nq/(m*m);a2=(1+r)*term+2*r*nq
    a3=term*term-4*nq*(n*n-p*p);disc=a2*a2-a1*a3
    root=jnp.sqrt(jnp.where(disc>0,disc,1.))
    value=jnp.abs((a2+jnp.where(disc>0,root,0.))/jnp.where(a1!=0,a1,1.))
    return jnp.where((disc>=0)&(a1!=0),value,jnp.nan)


def density(parameters,energy,x,y,t,*,mass,lepton_mass,current,table,constants,phase_constants,
            em_q2_min=None,probe_mass=0.):
    """Current-state d3sigma/dx dy d|t|, GeV^-4 per free H1 proton.

    E is in the struck-proton rest frame; this profile is stationary/on-shell.
    The caller supplies the pinned PDG proton mass as `mass`. No integrator
    rectangle is added to the point guard. The independently consumed phase
    DFR-t-max is explicit, even though its point derivative is locally zero.
    """
    if set(parameters)!=set(PARAMETER_KEYS):raise ValueError('Exactly two model controls and phase::DFR-t-max are required')
    if current not in ('CC','NC'):raise NotImplementedError('Only weak CC/NC free-proton diffraction is implemented')
    if table is None:return Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    if jnp.shape(table.total)!=(60,):raise ValueError('Native total pion table has 60 entries')
    e,xx,yy,tt,m,ml=map(jnp.asarray,(energy,x,y,t,mass,lepton_mass))
    valid=jnp.isfinite(e)&(e>=0)&jnp.isfinite(m)&(m>0)&jnp.isfinite(ml)&(ml>=0)
    valid &= jnp.isfinite(xx)&jnp.isfinite(yy)&jnp.isfinite(tt)&(e>=probe_mass)
    if em_q2_min is not None:
        valid &= jnp.isfinite(em_q2_min)
    for value in parameters.values():valid &= jnp.isfinite(value)
    valid &= (parameters['DFR-Ma']>0)&(parameters['phase::DFR-t-max']>0)
    for value in constants:valid &= jnp.isfinite(value)&(value>0)
    for value in phase_constants:valid &= jnp.isfinite(value)&(value>0)
    valid &= jnp.isfinite(table.log10_min)&jnp.isfinite(table.log10_step)&(table.log10_step>0)
    valid &= jnp.isfinite(table.low_momentum_scale)&(table.low_momentum_scale>0)&jnp.all(jnp.isfinite(table.total)&(jnp.asarray(table.total)>=0))
    # Mass conventions cannot silently mix off-shell phase space and PDG raw
    # factors. Their extension remains a separate profile.
    valid &= m==constants.proton_mass
    if em_q2_min is not None:
        phase_constants=phase_constants._replace(em_q2_min=jnp.maximum(0.,em_q2_min))
    se=jnp.where(valid&(e>0),e,3.);sm=jnp.where(valid,m,1.);sl=jnp.where(valid,ml,0.)
    sx=jnp.where(valid,xx,.1);sy=jnp.where(valid,yy,.4);st=jnp.where(valid,tt,.1)
    q=2*sm*se*sx*sy;w2=sm*sm+2*sm*se*sy-q;w=positive_sqrt(w2)
    phase_current=Current.EM if em_q2_min is not None else Current.CC if current=='CC' else Current.NC
    wl,wh,ql,qh,above=dis_limits(se,sm,sl,w,current=phase_current,constants=phase_constants)
    wq=valid&(e>0)&above&(wl>=0)&(ql>=0)&(w>=wl)&(w<=wh)&(q>=ql)&(q<=qh)
    mpi=constants.pion_mass if current=='CC' else constants.neutral_pion_mass
    tl=t_lower(jnp.where(wq,q,.1),jnp.where(wq,se*sy,1.),sm,mpi)
    supported=wq&jnp.isfinite(tl)&(st>=tl)&(st<=parameters['phase::DFR-t-max'])
    pe=jnp.where(supported,se,3.);py=jnp.where(supported,sy,.4);pq=jnp.where(supported,q,.1);pt=jnp.where(supported,st,.1)
    ma=jnp.where(supported,parameters['DFR-Ma'],1.);beta=jnp.where(supported,parameters['DFR-Beta'],1.)
    epi=pe*py-pt/(2*sm);sig=pion_total(epi,table,constants,current=current)
    raw=constants.gf**2*sm/(16*jnp.pi**3)*pe*(.93*constants.pion_mass)**2*(1-py)*(ma*ma/(ma*ma+pq))**2*sig*sig*jnp.exp(-beta*pt)
    if current=='NC':raw *= .5
    value=jnp.where(supported,raw,0.)
    status=jnp.where(~valid,Status.INVALID_INPUT,jnp.where((wq&~jnp.isfinite(tl))|~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    threshold=((.5*(phase_constants.proton_mass+phase_constants.neutron_mass)+phase_constants.pion_mass+ml)**2-m*m)/(2*m)
    boundary=(e==jnp.maximum(0.,threshold))|(wq&((w==wl)|(w==wh)|(q==ql)|(q==qh)|(st==tl)|(st==parameters['phase::DFR-t-max'])))
    p2=epi*epi-mpi*mpi;u=(jnp.log10(jnp.sqrt(jnp.where(p2>0,p2,1.)))-table.log10_min)/table.log10_step
    boundary |= supported&((p2==0)|((u>=0)&(u<=58)&(abs(u-jnp.round(u))<=32*jnp.finfo(jnp.float64).eps*jnp.maximum(1,abs(u)))))
    grad=jnp.where(valid&boundary,Status.UNDEFINED_DERIVATIVE,status)
    return Result(jnp.where(valid,value,jnp.nan),status,grad,jnp.nan)
