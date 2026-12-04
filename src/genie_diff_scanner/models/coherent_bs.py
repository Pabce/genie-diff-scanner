"""Berger–Sehgal 2015 coherent pion density, with its native 100-cell t rule.

This is the non-finite-mass variant. The pion-nucleon fit and pion-nucleus
coefficient arrays are explicit inputs; no native callback or table builder
is used. Raw statuses are domain checks, not quadrature qualification.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from .coherent_rs import Result,limits

PARAMETER_KEYS=('COH-Ma','COH-Ro','CabibboAngle')
class Constants(NamedTuple):
    gf:object
    proton_mass:object
    nucleon_mass:object
    pion_mass:object
    neutral_pion_mass:object
    fermi:object
    millibarn:object
    epsilon:object

class PionNucleonFit(NamedTuple):
    amplitude:object             # six resonance amplitudes
    mass:object                  # delta, resonances 2,3,5,6
    width:object
    delta_scale:object
    unit_factor:object
    total_plus:object            # weights of f1,f2,f3
    total_minus:object           # weights of f4,f5,f6
    elastic_plus:object          # weights of f1,f2
    elastic_minus:object         # weights of f4,f5,f6
    background_total_plus:object # P, P², P³
    background_total_minus:object
    background_elastic_minus:object
    high_threshold:object       # total+,total-,elastic+,elastic-
    high_constant:object
    high_inverse:object

class PionNucleusTable(NamedTuple):
    kinetic_energy:object
    amplitude:object
    slope:object
    factor:object


def pion_nucleon_cross_sections(energy,*,current,fit,constants):
    """Native Berger total/elastic pion–nucleon fit, in GeV^-2."""
    c=constants;mpi=c.pion_mass if current=='CC' else c.neutral_pion_mass
    p2=jnp.asarray(energy)**2-mpi*mpi;active=p2>0
    p=jnp.sqrt(jnp.where(active,p2,1.));epi=jnp.sqrt(mpi*mpi+p*p)
    s=c.proton_mass**2+mpi*mpi+2*epi*c.proton_mass;w=jnp.sqrt(s)
    pc=jnp.sqrt((s-(mpi+c.proton_mass)**2)*(s-(mpi-c.proton_mass)**2))/(2*w)
    masses=jnp.asarray(fit.mass);arg=(masses*masses-(c.proton_mass+mpi)**2)*(masses*masses-(c.proton_mass-mpi)**2)
    reference=jnp.sqrt(jnp.maximum(arg,0.))/(2*masses)
    ratios=pc[...,None]/reference
    widths=jnp.asarray(fit.width)*ratios**jnp.asarray([0.,3.,3.,1.,1.])
    delta=fit.width[0]*(fit.delta_scale*pc)**3/(1+(fit.delta_scale*pc)**2)
    widths=widths.at[...,0].set(delta)
    kernel=fit.unit_factor*8*jnp.pi/pc[...,None]**2*widths**2/(4*(w[...,None]-masses)**2+widths**2)
    a=jnp.asarray(fit.amplitude);f123=kernel[...,:3]*a[:3]
    f456=kernel[...,jnp.asarray([0,3,4])]*a[jnp.asarray([3,4,5])]
    powers=jnp.stack((p,p*p,p**3),axis=-1)
    plus=jnp.sum(f123*jnp.asarray(fit.total_plus),axis=-1)+jnp.sum(powers*jnp.asarray(fit.background_total_plus),axis=-1)
    minus=jnp.sum(f456*jnp.asarray(fit.total_minus),axis=-1)+jnp.sum(powers*jnp.asarray(fit.background_total_minus),axis=-1)
    ep=jnp.sum(f123[...,:2]*jnp.asarray(fit.elastic_plus),axis=-1)
    em=jnp.sum(f456*jnp.asarray(fit.elastic_minus),axis=-1)+jnp.sum(powers*jnp.asarray(fit.background_elastic_minus),axis=-1)
    values=jnp.stack((plus,minus,ep,em),axis=-1)
    high=jnp.asarray(fit.high_constant)+jnp.asarray(fit.high_inverse)/p[...,None]**jnp.asarray([.5,.5,1.,1.])
    values=jnp.where(p[...,None]>jnp.asarray(fit.high_threshold),high,values)
    total=(values[...,0]+values[...,1])/2*c.millibarn;elastic=(values[...,2]+values[...,3])/2*c.millibarn
    return jnp.where(active,total,0.),jnp.where(active,elastic,0.)


def pion_nucleus_dsigma_dt(kinetic_energy,momentum,t,*,mass_number,table):
    """Native carbon interpolation/extrapolation in A; output mb/GeV²."""
    edges=jnp.asarray(table.kinetic_energy);energy=jnp.asarray(kinetic_energy)
    # Native strict > selects the interval immediately below an exact knot.
    i=jnp.clip(jnp.searchsorted(edges,energy,side='left')-1,0,11)
    def entry(index):
        factor=jnp.asarray(table.factor)[index];a=jnp.asarray(table.amplitude)[index];b=jnp.asarray(table.slope)[index]
        value=2*factor*factor*a*(mass_number/12.)**1.3333333*jnp.exp(-b*(mass_number/12.)**.6666666*t*factor*factor/(momentum*momentum))
        return jnp.where(index==0,0.,value)
    low,high=entry(i),entry(i+1)
    value=low+(high-low)*(energy-edges[i])/(edges[i+1]-edges[i])
    return jnp.where(energy<=edges[-1],value/(2*momentum*momentum),0.)


def _valid(parameters,e,mt,ml,c,fit,table):
    good=jnp.isfinite(e)&(e>=0)&jnp.isfinite(mt)&(mt>0)&jnp.isfinite(ml)&(ml>=0)
    for v in parameters.values():good &= jnp.isfinite(v)
    good &= (parameters['COH-Ma']>0)&(parameters['COH-Ro']>0)
    for v in c:good &= jnp.isfinite(v)&(v>0)
    good &= c.epsilon<.5
    for v in fit:good &= jnp.all(jnp.isfinite(jnp.asarray(v)))
    good &= jnp.all(jnp.asarray(fit.mass)>c.proton_mass+c.pion_mass)&jnp.all(jnp.asarray(fit.width)>0)&(fit.delta_scale>0)&(fit.unit_factor>0)
    good &= jnp.all(jnp.asarray(fit.amplitude)>=0)&jnp.all(jnp.asarray(fit.high_threshold)>0)
    if table is not None:
        for v in table:good &= jnp.all(jnp.isfinite(jnp.asarray(v)))
        good &= jnp.all(jnp.diff(jnp.asarray(table.kinetic_energy))>0)&(table.kinetic_energy[0]>=0)
        for v in (table.amplitude,table.slope,table.factor):good &= jnp.all(jnp.asarray(v)>=0)
    return good


def density(parameters,energy,q2,y,*,mass_number,target_mass,lepton_mass,current,
            use_rs_pion_xsec,fit,nucleus_table,constants):
    """Native d²σ/dQ²dy, GeV^-4 per nucleus, stationary lab energy.

    `use_rs_pion_xsec` selects RS-style nuclear scaling of the Berger fit;
    it never selects the original RS pion lookup table. The owning native
    point model integrates t using exactly 100 logarithmic midpoint cells.
    """
    if set(parameters)!=set(PARAMETER_KEYS):raise ValueError('All three BS point XML controls are required')
    if type(mass_number) is not int or mass_number<=1:raise NotImplementedError('Nuclear target A>1 required')
    if current not in ('CC','NC'):raise NotImplementedError('Only weak CC/NC supported')
    if type(use_rs_pion_xsec) is not bool:raise TypeError('Explicit discrete pion-response selector required')
    if fit is None or (not use_rs_pion_xsec and nucleus_table is None):return Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    shapes={'amplitude':(6,),'mass':(5,),'width':(5,),'total_plus':(3,),'total_minus':(3,),'elastic_plus':(2,),'elastic_minus':(3,),'background_total_plus':(3,),'background_total_minus':(3,),'background_elastic_minus':(3,),'high_threshold':(4,),'high_constant':(4,),'high_inverse':(4,)}
    if any(jnp.shape(getattr(fit,k))!=s for k,s in shapes.items()):raise ValueError('Berger fit input dimensions differ from native profile')
    if nucleus_table is not None and any(jnp.shape(v)!=(13,) for v in nucleus_table):raise ValueError('Pion-nucleus input requires four 13-entry arrays')
    e,q,yy,mt,ml=map(jnp.asarray,(energy,q2,y,target_mass,lepton_mass));c=constants
    good=_valid(parameters,e,mt,ml,c,fit,None if use_rs_pion_xsec else nucleus_table)&jnp.isfinite(q)&jnp.isfinite(yy)
    se=jnp.where(good&(e>0),e,5.);sm=jnp.where(good,mt,12.);sl=jnp.where(good,ml,0.)
    xl,xh,yl,yh,above,threshold=limits(se,sm,sl,current=current,constants=c)
    safe_y=jnp.where((yy>0)&jnp.isfinite(yy),yy,.5);x=q/(2*sm*se*safe_y)
    supported=good&(e>threshold)&(x>=xl)&(x<=xh)&(yy>=yl)&(yy<=yh)
    ep=jnp.where(supported,se,5.);yp=jnp.where(supported,yy,.4);qp=jnp.where(supported,q,.02)
    mpi=c.pion_mass if current=='CC' else c.neutral_pion_mass;nu=ep*yp
    w2=sm*sm-qp+2*nu*sm;arg=(2*sm*(nu-mpi)-qp-mpi*mpi)*(2*sm*(nu+mpi)-qp-mpi*mpi)
    physical=(arg>0)&(w2>0)
    pstar=jnp.sqrt(jnp.where(physical,arg,1.))/(2*jnp.sqrt(jnp.where(physical,w2,1.)))
    front=c.gf*c.gf*(.93*mpi)**2/(4*jnp.pi*jnp.pi)*ep*(1-yp)/jnp.sqrt(nu*nu+qp)*(1-qp/(4*ep*ep*(1-yp)))
    active=supported&physical&(front>0)
    # Neutral inputs prevent singular inactive traces without changing support.
    pn=jnp.where(active,nu,1.);pq=jnp.where(active,qp,.02);pp=jnp.where(active,pstar,1.);pm=jnp.where(good,sm,12.)
    ma=jnp.where(good,parameters['COH-Ma'],1.);ro=jnp.where(good,parameters['COH-Ro'],1.);ga=ma*ma/(ma*ma+pq)
    xraw=pq/(2*pm*pn);ratio=mpi*mpi/(pn*pn);ta=1+pm*xraw/pn-.5*ratio;tb=jnp.sqrt(1+2*pm*xraw/pn)*jnp.sqrt(jnp.maximum(1-ratio,0.))
    tlo=jnp.maximum(2*pn*pn*(ta-tb),1e-8);thi=2*pn*pn*(ta+tb)
    step=jnp.abs(jnp.log(thi)-jnp.log(tlo))/100
    t=jnp.exp(jnp.log(tlo)[...,None]+step[...,None]*(jnp.arange(100)+.5));weights=t*step[...,None]
    total,elastic=pion_nucleon_cross_sections(pn,current=current,fit=fit,constants=c)
    a13=mass_number**(1/3);ro2=(ro*c.fermi)**2;absorption=jnp.exp(-9*a13*(total-elastic)/(16*jnp.pi*ro2));slope=.33333*ro2*a13*a13
    rs=(mass_number**2*absorption/(16*jnp.pi)*total**2)[...,None]*jnp.exp(-slope[...,None]*t)
    kinetic=pn-mpi-(pq+mpi*mpi)/(2*pm)
    if use_rs_pion_xsec:response=rs
    else:
        low=pion_nucleus_dsigma_dt(kinetic[...,None],pp[...,None],t,mass_number=mass_number,table=nucleus_table)*c.millibarn
        response=jnp.where(kinetic[...,None]<=1.,low,rs)
    value=front*ga*ga*jnp.sum(weights*response,axis=-1)
    if current=='CC':
        qmin=sl*sl*yp/(1-yp);correction=(ga-.5*qmin/(pq+c.pion_mass**2))**2+.25*yp*qmin*(pq-qmin)/(pq+c.pion_mass**2)**2
        value=value/(ga*ga)*jnp.cos(jnp.where(good,parameters['CabibboAngle'],0.))**2*2*jnp.where(pq>qmin,correction,0.)
    value=jnp.where(active,value,0.)
    status=jnp.where(~good,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    # No arbitrary geometry/table derivative certificate before boundary audit.
    return Result(jnp.where(good,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)
