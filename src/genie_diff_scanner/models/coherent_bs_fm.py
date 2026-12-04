"""Finite-target-mass Berger–Sehgal coherent pion density.

The three XML controls remain live. Pion-fit/table inputs and support follow
this distinct native algorithm, with Epi=E*y-t/(2*Mtarget); no t quadrature
or native callback is part of the point density. General geometry derivatives
and degenerate native angular expressions are explicitly unqualified.
"""
import jax
import jax.numpy as jnp
from genie_diff_scanner.core.contracts import Status
from .coherent_rs import Result,limits
from .coherent_bs import (PARAMETER_KEYS,Constants,PionNucleonFit,PionNucleusTable,
    pion_nucleon_cross_sections,pion_nucleus_dsigma_dt,_valid)

def density(parameters,energy,q2,y,t,*,mass_number,target_mass,lepton_mass,current,
            use_rs_pion_xsec,fit,nucleus_table,constants,signed_native_compatibility=False,
            literal_angular=False,physical_angular=False):
    """Native d³σ/dQ²dy dt, GeV^-6 per nucleus, stationary lab energy.

    `use_rs_pion_xsec` selects RS-style nuclear scaling of the Berger fit;
    it never selects the original RS pion lookup table. The finite-target-mass native
    point model retains t and evaluates its recoil-dependent pion energy.
    """
    if set(parameters)!=set(PARAMETER_KEYS):raise ValueError('All three BS point XML controls are required')
    if type(mass_number) is not int or mass_number<=1:raise NotImplementedError('Nuclear target A>1 required')
    if current not in ('CC','NC'):raise NotImplementedError('Only weak CC/NC supported')
    if type(use_rs_pion_xsec) is not bool:raise TypeError('Explicit discrete pion-response selector required')
    if fit is None or (not use_rs_pion_xsec and nucleus_table is None):return Result(jnp.nan,Status.MISSING_ASSET,Status.MISSING_ASSET,jnp.nan)
    shapes={'amplitude':(6,),'mass':(5,),'width':(5,),'total_plus':(3,),'total_minus':(3,),'elastic_plus':(2,),'elastic_minus':(3,),'background_total_plus':(3,),'background_total_minus':(3,),'background_elastic_minus':(3,),'high_threshold':(4,),'high_constant':(4,),'high_inverse':(4,)}
    if any(jnp.shape(getattr(fit,k))!=s for k,s in shapes.items()):raise ValueError('Berger fit input dimensions differ from native profile')
    if nucleus_table is not None and any(jnp.shape(v)!=(13,) for v in nucleus_table):raise ValueError('Pion-nucleus input requires four 13-entry arrays')
    e,q,yy,tt,mt,ml=map(jnp.asarray,(energy,q2,y,t,target_mass,lepton_mass));c=constants
    good=_valid(parameters,e,mt,ml,c,fit,None if use_rs_pion_xsec else nucleus_table)&jnp.isfinite(q)&jnp.isfinite(yy)&jnp.isfinite(tt)&(tt>=0)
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
    pt=jnp.where(active,tt,.02);epi=pn-pt/(2*pm);ppi2=epi*epi-mpi*mpi
    ppi=jnp.sqrt(jnp.where(ppi2>0,ppi2,1.));ppi=jnp.where(ppi2>0,ppi,0.)
    recoil=pn-epi
    denominator=2*(recoil*epi-ppi*jnp.sqrt(recoil*recoil+pt))
    numerator=pt-pq-mpi*mpi
    costheta=numerator/jnp.where(denominator!=0,denominator,1.)
    angular=(denominator!=0)&(costheta>=-1)&(costheta<=1)
    if literal_angular:
        # Native IEEE nonzero/0 is rejected by the comparisons. Exact 0/0
        # passes both comparisons, leaving the native response arithmetic.
        angular|=(denominator==0)&(numerator==0)
    total,elastic=pion_nucleon_cross_sections(epi,current=current,fit=fit,constants=c)
    a13=mass_number**(1/3);ro2=(ro*c.fermi)**2;absorption=jnp.exp(-9*a13*(total-elastic)/(16*jnp.pi*ro2));slope=.33333*ro2*a13*a13
    rs=mass_number**2*absorption/(16*jnp.pi)*total**2*jnp.exp(-slope*pt)
    kinetic=epi-mpi
    if use_rs_pion_xsec:response=rs
    else:
        low=pion_nucleus_dsigma_dt(kinetic,pp,pt,mass_number=mass_number,table=nucleus_table)*c.millibarn
        response=jnp.where(kinetic<=1.,low,rs)
    value=front*ga*ga*response
    if current=='CC':
        qmin=sl*sl*yp/(1-yp);correction=(ga-.5*qmin/(pq+c.pion_mass**2))**2+.25*yp*qmin*(pq-qmin)/(pq+c.pion_mass**2)**2
        value=value/(ga*ga)*jnp.cos(jnp.where(good,parameters['CabibboAngle'],0.))**2*2*jnp.where(pq>qmin,correction,0.)
    value=jnp.where(active&angular,value,0.)
    # Exact 0/0 is a singular physical point. A nonzero numerator over zero
    # instead gives |cosθ|=∞ and is excluded by the native comparisons.
    if not literal_angular:
        degenerate=(denominator==0)&((numerator==0)|(not physical_angular))
        value=jnp.where(active&degenerate,jnp.nan,value)
    status=jnp.where(~good,Status.INVALID_INPUT,jnp.where(~jnp.isfinite(value)|((value<0)&(not signed_native_compatibility)),Status.UNQUALIFIED,jnp.where(value==0,Status.PHYSICAL_ZERO,Status.OK)))
    # No arbitrary geometry/table derivative certificate before boundary audit.
    return Result(jnp.where(good,value,jnp.nan),status,jnp.where(status>1,status,Status.UNQUALIFIED),jnp.nan)
