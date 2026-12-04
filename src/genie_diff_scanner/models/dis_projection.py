"""Stationary-hit outgoing-lepton projection of explicit DIS density profiles.

The exact incident mass belongs to the coordinate map. Native QPM/structure
kinematics keep their separately defined xy approximations. This module changes
only measure, not that cross-section model. Moving nuclear targets require a
three-dimensional boost/azimuth projection and are outside this API.
"""
import jax.numpy as jnp
from . import dis_general,charm_dis,kno_dis,kno_cached


def to_xy(energy,eprime,cosine,*,mass,lepton_mass,incident_mass):
    """x, y, |d(x,y)/d(Eprime,cosine)| on the invertible stationary-hit domain."""
    e,ep,c,m,ml,mi=map(jnp.asarray,(energy,eprime,cosine,mass,lepton_mass,incident_mass))
    valid=(jnp.all(jnp.isfinite(jnp.stack((e,ep,c,m,ml,mi))))&(m>0)&(mi>=0)&(ml>=0)
           &(e>mi)&(ep>ml)&(ep<e)&(jnp.abs(c)<=1))
    pi=jnp.sqrt(jnp.where(e>mi,e*e-mi*mi,1.))
    pf=jnp.sqrt(jnp.where(ep>ml,ep*ep-ml*ml,1.))
    nu=jnp.where(ep<e,e-ep,1.);es=jnp.where(e>mi,e,1.);ms=jnp.where(m>0,m,1.)
    q2=2*(e*ep-pi*pf*c)-mi*mi-ml*ml
    result=(q2/(2*ms*nu),nu/es,pi*pf/(ms*es*nu))
    return tuple(jnp.where(valid,z,jnp.nan) for z in result)


def from_xy(energy,x,y,*,mass,lepton_mass,incident_mass):
    """Inverse coordinate map; NaN for noninvertible or malformed inputs."""
    e,x,y,m,ml,mi=map(jnp.asarray,(energy,x,y,mass,lepton_mass,incident_mass))
    ep=e*(1-y);q2=2*m*e*x*y
    valid=(jnp.all(jnp.isfinite(jnp.stack((e,x,y,m,ml,mi))))&(m>0)&(mi>=0)&(ml>=0)
           &(e>mi)&(ep>ml)&(y>0)&(y<1))
    pi=jnp.sqrt(jnp.where(e>mi,e*e-mi*mi,1.));pf=jnp.sqrt(jnp.where(ep>ml,ep*ep-ml*ml,1.))
    c=(2*e*ep-q2-mi*mi-ml*ml)/(2*pi*pf)
    return tuple(jnp.where(valid,z,jnp.nan) for z in (ep,c))


def density(grid,parameters,energy,eprime,cosine,*,family='QPM',incident_mass,join_mode=None,**options):
    """d²σ/dEprime dcos(theta), GeV^-3; divide by 2π for a per-sr density.

    Scalar input. Finite out-of-support coordinates yield physical zero, while
    noninvertible endpoint coordinates and malformed model inputs yield NaN.
    The ordinary direct-density flag contract is retained. No momentum fold,
    fresh-native-total flags or automatic derivative qualification is implied.
    """
    if family not in ('QPM','CHARM','KNO'):raise ValueError('Explicit QPM/CHARM/KNO family required')
    if (family=='KNO' and join_mode not in ('cached','uncached')) or (family!='KNO' and join_mode is not None):raise ValueError('KNO requires an explicit cached/uncached join mode; other families require None')
    e,ep,c,mi=map(jnp.asarray,(energy,eprime,cosine,incident_mass))
    m=options['mass'];ml=options['lepton_mass']
    valid=(jnp.isfinite(e)&jnp.isfinite(ep)&jnp.isfinite(c)&jnp.isfinite(mi)&(e>mi)&(mi>=0)
           &jnp.isfinite(m)&(m>0)&jnp.isfinite(ml)&(ml>=0)&(ep>=0)&(jnp.abs(c)<=1)&(ep!=ml)&(ep!=e))
    x,y,jac=to_xy(e,ep,c,mass=m,lepton_mass=ml,incident_mass=mi)
    mapped=valid&jnp.isfinite(x)&jnp.isfinite(y)&(x>=0)&(x<=1)&(y>0)&(y<1)
    xs=jnp.where(mapped,x,.2);ys=jnp.where(mapped,y,.4);es=jnp.where(mapped,e,10.)
    if family=='QPM':value=dis_general.qpm_dxy(grid,parameters,es,xs,ys,**options)
    elif family=='CHARM':value=charm_dis.aivazis_dxy(grid,parameters,es,xs,ys,**options)
    elif join_mode=='uncached':value=kno_dis.uncached_dxy(grid,parameters,es,xs,ys,**options)
    else:
        cache=kno_cached.build(parameters['join'],parameters['hadronizer'],probe_pdg=options['probe_pdg'],hit_pdg=options['hit_pdg'],current=options['current'])
        bare=dis_general.qpm_dxy(grid,parameters['dis'],es,xs,ys,**options)
        mn=options.get('nucleon_mass',.938272081 if options['hit_pdg']==2212 else .939565413)
        value=jnp.maximum(0.,bare*kno_cached.evaluate(cache,parameters['join'],es,xs,ys,nucleon_mass=mn,current=options['current']))
    return jnp.where(valid&jnp.isfinite(value),jnp.where(mapped,value*jnp.where(mapped,jac,1.),0.),jnp.nan)
