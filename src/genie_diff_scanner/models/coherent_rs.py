"""Original Rein-Sehgal coherent pion density and deterministic xy measure.

This is ReinSehgalCOHPiPXSec, including its analytic t integral and optional
modified-PCAC factor. It is not Berger-Sehgal, its finite-mass variant, or
Alvarez-Ruso. Pion data and native constants are explicit portable inputs;
production never reads GENIE or invokes a native callback.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status

PARAMETER_KEYS=('COH-Ma','COH-Ro','COH-ReImAmpl')

class Constants(NamedTuple):
    gf: object
    nucleon_mass: object
    pion_mass: object
    neutral_pion_mass: object
    fermi: object
    millibarn: object
    epsilon: object

class PionTable(NamedTuple):
    total: object
    inelastic: object
    log10_min: object
    log10_step: object
    low_momentum_scale: object

class Result(NamedTuple):
    value: object
    value_status: object
    gradient_status: object
    numerical_error: object

class Nodes(NamedTuple):
    x: object
    y: object
    weights: object
    nonempty: object


def _selectors(parameters,mass_number,current,modified_pcac,table):
    if set(parameters)!=set(PARAMETER_KEYS):raise ValueError('Exactly the three RS continuous XML controls are required')
    if type(mass_number) is not int or mass_number<=1:raise NotImplementedError('RS coherent requires a nuclear target with integer A>1')
    if current not in ('CC','NC'):raise NotImplementedError('RS coherent is weak CC/NC only')
    if type(modified_pcac) is not bool:raise TypeError('Modified PCAC is an explicit discrete selector')
    if table is not None and (jnp.shape(table.total)!=(60,) or jnp.shape(table.inelastic)!=(60,)):
        raise ValueError('The native pion profile requires two 60-entry tables')


def _valid(parameters,e,mt,ml,table,c):
    good=jnp.isfinite(e)&(e>=0)&jnp.isfinite(mt)&(mt>0)&jnp.isfinite(ml)&(ml>=0)
    for v in parameters.values():good &= jnp.isfinite(v)
    good &= (parameters['COH-Ma']>0)&(parameters['COH-Ro']>0)
    for v in c:good &= jnp.isfinite(v)&(v>0)
    good &= c.epsilon<.5
    good &= jnp.isfinite(table.log10_min)&jnp.isfinite(table.log10_step)&(table.log10_step>0)
    good &= jnp.isfinite(table.low_momentum_scale)&(table.low_momentum_scale>0)
    for values in (table.total,table.inelastic):good &= jnp.all(jnp.isfinite(values)&(jnp.asarray(values)>=0))
    return good


def limits(energy,target_mass,lepton_mass,*,current,constants):
    """Native lab-frame threshold and rectangular x/y support.

    Both currents use charged pion mass in YLim. Only the threshold uses the
    neutral pion mass for NC; the RS density itself also uses charged pion mass.
    """
    c=constants;e=jnp.asarray(energy);safe=jnp.where(e>0,e,1.)
    produced=c.pion_mass if current=='CC' else c.neutral_pion_mass
    threshold=lepton_mass+produced+(lepton_mass+produced)**2/(2*target_mass)
    return c.epsilon,1-c.epsilon,c.pion_mass/safe+c.epsilon,1-lepton_mass/safe-c.epsilon,e>threshold,threshold


def pion_cross_sections(energy,table,constants):
    """Native log-momentum interpolation, including endpoint discontinuities.

    Below the first knot native uses P/0.1059; above interval 57 it selects
    entry 59 directly. These conventions are preserved, not smoothed.
    """
    c=constants;ee=jnp.asarray(energy);p2=ee*ee-c.pion_mass*c.pion_mass
    p=jnp.sqrt(jnp.where(p2>0,p2,1.));logp=jnp.log10(p)
    u=(logp-table.log10_min)/table.log10_step
    # Native truncation toward zero matters only below zero, where the explicit
    # low-momentum branch is selected. Integer indexing is bounded for tracing.
    n=jnp.trunc(u).astype(jnp.int32)+1;index=jnp.clip(n,1,59)
    def interpolate(values):
        values=jnp.asarray(values);fraction=(logp-(table.log10_min+(index-1)*table.log10_step))/table.log10_step
        middle=values[index-1]+fraction*(values[index]-values[index-1])
        v=jnp.where(logp<table.log10_min,p/table.low_momentum_scale*values[0],jnp.where(n>58,values[59],middle))
        return jnp.where(p2>0,v*c.millibarn,0.)
    return interpolate(table.total),interpolate(table.inelastic)


def _raw(parameters,e,x,y,*,mass_number,lepton_mass,current,modified_pcac,table,constants):
    c=constants;epi=y*e;epi2=epi*epi;q2=2*x*y*c.nucleon_mass*e
    ma2=parameters['COH-Ma']**2;prop=(ma2/(ma2+q2))**2
    total,inelastic=pion_cross_sections(epi,table,c)
    a13=mass_number**(1/3);ro2=(parameters['COH-Ro']*c.fermi)**2
    absorption=jnp.exp(-9*a13*inelastic/(16*jnp.pi*ro2));b=.33333*ro2*a13*a13
    mxepi=c.nucleon_mass*x/epi;massratio=c.pion_mass**2/epi2
    ta=1+mxepi-.5*massratio;tb=jnp.sqrt(1+2*mxepi)*jnp.sqrt(jnp.maximum(1-massratio,0.))
    tmin=2*epi2*(ta-tb);tmax=2*epi2*(ta+tb)
    tint=(jnp.exp(-b*tmin)-jnp.exp(-b*tmax))/b
    result=c.gf*c.gf*c.nucleon_mass/(32*jnp.pi**3)*(.93*c.pion_mass)**2*mass_number**2*e*(1-y)*total**2*(1+parameters['COH-ReImAmpl']**2)*prop*absorption*tint
    if current=='CC':
        correction=jnp.ones_like(result)
        if modified_pcac:
            qmin=lepton_mass**2*y/(1-y)
            c1=(1-.5*qmin/(q2+c.pion_mass**2))**2
            c2=.25*y*qmin*(q2-qmin)/(q2+c.pion_mass**2)**2
            correction=jnp.where(q2>qmin,c1+c2,0.)
        result *= 2*correction
    return result


def density(parameters,energy,x,y,*,mass_number,target_mass,lepton_mass,current,
            modified_pcac,table,constants):
    """Native d²σ/dxdy in GeV^-2 per nucleus, lab-frame beam energy.

    Status expresses numeric/domain validity, not numerical qualification.
    Boundary derivatives and pion-table slope/jump points are not promoted.
    """
    _selectors(parameters,mass_number,current,modified_pcac,table)
    if table is None:return Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    e,xx,yy,mt,ml=map(jnp.asarray,(energy,x,y,target_mass,lepton_mass))
    good=_valid(parameters,e,mt,ml,table,constants)&jnp.isfinite(xx)&jnp.isfinite(yy)
    safe_e=jnp.where(good&(e>0),e,10.);safe_mt=jnp.where(good,mt,10.);safe_ml=jnp.where(good,ml,0.)
    xl,xh,yl,yh,above,threshold=limits(safe_e,safe_mt,safe_ml,current=current,constants=constants)
    supported=good&(e>threshold)&(xx>=xl)&(xx<=xh)&(yy>=yl)&(yy<=yh)
    ep=jnp.where(supported,e,10.);xp=jnp.where(supported,xx,.1);yp=jnp.where(supported,yy,.5)
    pp={k:jnp.where(good,v,1.) for k,v in parameters.items()}
    value=jnp.where(supported,_raw(pp,ep,xp,yp,mass_number=mass_number,lepton_mass=safe_ml,current=current,modified_pcac=modified_pcac,table=table,constants=constants),0.)
    status=jnp.where(~good,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    boundary=(e==threshold)|((e>threshold)&((xx==xl)|(xx==xh)|(yy==yl)|(yy==yh)))
    momentum=jnp.sqrt(jnp.maximum((ep*yp)**2-constants.pion_mass**2,1e-100));u=(jnp.log10(momentum)-table.log10_min)/table.log10_step
    boundary |= supported&(u>=0)&(u<=58)&(abs(u-jnp.round(u))<=16*jnp.finfo(jnp.float64).eps*jnp.maximum(1,abs(u)))
    if current=='CC' and modified_pcac:boundary |= supported&(2*xp*yp*constants.nucleon_mass*ep==safe_ml**2*yp/(1-yp))
    grad=jnp.where(good&boundary,Status.UNDEFINED_DERIVATIVE,status)
    return Result(jnp.where(good,value,jnp.nan),status,grad,jnp.nan)


def _edges(cuts):
    ordered=jnp.sort(cuts,stable=True)
    def follow(previous,cut):
        edge=jnp.where(cut==previous,previous,cut)
        return edge,edge
    _,tail=jax.lax.scan(follow,ordered[0],ordered[1:])
    return jnp.concatenate((ordered[:1],tail))


def nodes(energy,*,target_mass,lepton_mass,current,modified_pcac,table,constants,
          y_order=12,x_order=16,x_panels=8,bounds=None):
    """Live log-pion-momentum and log-x rule for the native xy measure.

    Every native pion-table breakpoint is explicit. Modified PCAC support is
    integrated from its live lower x boundary; no finite-difference masking of
    a moving zero surface is used. Exact duplicate numerical edges share their
    tangent. Numerical orders are static and need independent refinement.
    """
    if any(type(n) is not int or n<2 for n in (y_order,x_order,x_panels)):
        raise ValueError('Static quadrature counts >=2 required')
    c=constants;e=jnp.asarray(energy);es=jnp.where(e>0,e,10.)
    xl,xh,yl,yh,above,_=limits(es,target_mass,lepton_mass,current=current,constants=c)
    if bounds is not None:
        bx0,bx1,by0,by1 = bounds
        xl,xh = jnp.maximum(xl,bx0),jnp.minimum(xh,bx1)
        yl,yh = jnp.maximum(yl,by0),jnp.minimum(yh,by1)
        above = above & (xh > xl)
        xl,xh = jnp.where(above,xl,.1),jnp.where(above,xh,.1)
    if current=='CC' and modified_pcac:yh=jnp.minimum(yh,1-lepton_mass**2/(2*c.nucleon_mass*es*xh))
    opened=above&(e>0)&(yh>yl)
    low=jnp.where(opened,yl,.2);high=jnp.where(opened,yh,.2);en=jnp.where(opened,es,10.)
    plo=jnp.sqrt(jnp.maximum((en*low)**2-c.pion_mass**2,1e-100));phi=jnp.sqrt(jnp.maximum((en*high)**2-c.pion_mass**2,1e-100))
    loglo,loghi=jnp.log(plo),jnp.log(phi)
    cuts=[jnp.asarray([loglo,loghi]),jnp.log(10.)*(table.log10_min+jnp.arange(59)*table.log10_step)]
    if current=='CC' and modified_pcac:
        crossing=1-lepton_mass**2/(2*c.nucleon_mass*en*xl)
        cross_p=jnp.sqrt(jnp.where((crossing>low)&(crossing<high),(en*crossing)**2-c.pion_mass**2,plo*plo))
        cuts.append(jnp.atleast_1d(jnp.log(cross_p)))
    cuts.append(jnp.linspace(loglo,loghi,9)[1:-1]);edges=_edges(jnp.clip(jnp.concatenate(cuts),loglo,loghi))
    yn,yw=np.polynomial.legendre.leggauss(y_order);xn,xw=np.polynomial.legendre.leggauss(x_order)
    width=edges[1:]-edges[:-1];lp=(edges[:-1,None]+width[:,None]*jnp.asarray((yn+1)/2)).ravel();p=jnp.exp(lp)
    y=jnp.hypot(p,c.pion_mass)/en;wy=(width[:,None]*jnp.asarray(yw/2)).ravel()*p*p/(en*en*y)
    xlo=jnp.full_like(y,xl)
    if current=='CC' and modified_pcac:xlo=jnp.maximum(xlo,lepton_mass**2/(2*c.nucleon_mass*en*(1-y)))
    active=(xlo<xh)&opened;xlo=jnp.where(active,xlo,xh)
    logwidth=jnp.log(xh/xlo)/x_panels
    x=xlo[:,None,None]*jnp.exp(logwidth[:,None,None]*(jnp.arange(x_panels)[None,:,None]+jnp.asarray((xn+1)/2)[None,None,:]))
    weights=wy[:,None,None]*x*logwidth[:,None,None]*jnp.asarray(xw/2)[None,None,:]
    weights=jnp.where(active[:,None,None],weights,0.)
    return Nodes(x.ravel(),jnp.broadcast_to(y[:,None,None],x.shape).ravel(),weights.ravel(),opened)


def integral(parameters,energy,*,mass_number,target_mass,lepton_mass,current,
             modified_pcac,table,constants,y_order=12,x_order=16,x_panels=8,bounds=None):
    """Raw deterministic native-domain total, GeV^-2 per nucleus.

    numerical_error is NaN: the fixed rule alone estimates no error. Promotion
    requires recorded value and derivative refinement plus native comparisons.
    """
    _selectors(parameters,mass_number,current,modified_pcac,table)
    if table is None:return Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    good=_valid(parameters,jnp.asarray(energy),jnp.asarray(target_mass),jnp.asarray(lepton_mass),table,constants)
    if bounds is not None:
        bounds = jnp.asarray(bounds)
        if bounds.shape != (4,):
            raise ValueError('RS bins require [x lower, x upper, y lower, y upper]')
        good &= jnp.all(jnp.isfinite(bounds)) & (bounds[1] >= bounds[0]) & (bounds[3] >= bounds[2])
        bounds = jnp.where(good,bounds,jnp.asarray([0.,0.,0.,0.]))
    e=jnp.where(good,energy,10.);mt=jnp.where(good,target_mass,10.);ml=jnp.where(good,lepton_mass,0.)
    pp={k:jnp.where(good,v,1.) for k,v in parameters.items()}
    nd=nodes(e,target_mass=mt,lepton_mass=ml,current=current,modified_pcac=modified_pcac,table=table,constants=constants,y_order=y_order,x_order=x_order,x_panels=x_panels,bounds=bounds)
    active=nd.weights!=0
    raw=_raw(pp,jnp.where(nd.nonempty,e,10.),jnp.where(active,nd.x,.1),jnp.where(active,nd.y,.5),mass_number=mass_number,lepton_mass=ml,current=current,modified_pcac=modified_pcac,table=table,constants=constants)
    value=jnp.sum(jnp.where(active,nd.weights*raw,0.))
    status=jnp.where(~good,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|(value<0),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    *_,threshold=limits(e,mt,ml,current=current,constants=constants)
    # A live support endpoint crossing either actual pion-table jump creates
    # a geometry derivative kink, even though the three XML partials at fixed
    # geometry remain ordinary. Conservatively flag floating-point ties.
    c=constants
    _,xh,yl,yh,above,_=limits(e,mt,ml,current=current,constants=c)
    safe_e=jnp.where(e>0,e,10.)
    at_opening=above&(abs(yh-yl)<=32*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(abs(yl),abs(yh))))
    if current=='CC' and modified_pcac:yh=jnp.minimum(yh,1-ml**2/(2*c.nucleon_mass*safe_e*xh))
    endpoints=jnp.asarray([e*yl,e*yh])
    jumps=jnp.hypot(c.pion_mass,10.**(table.log10_min+jnp.asarray([0.,58.])*table.log10_step))
    tolerance=32*jnp.finfo(jnp.float64).eps*jnp.maximum(1.,jnp.maximum(abs(endpoints[:,None]),abs(jumps[None,:])))
    at_jump=above&(yh>yl)&jnp.any(abs(endpoints[:,None]-jumps[None,:])<=tolerance)
    grad=jnp.where(good&((e==threshold)|at_jump|at_opening),Status.UNDEFINED_DERIVATIVE,status)
    return Result(jnp.where(good,value,jnp.nan),status,grad,jnp.nan)
