"""Finite outgoing-lepton bins for the free MK supported-density profile.

Both massive branches are retained. Live Eprime panels resolve every W/cosine
boundary intersection; inner cosine panels resolve all resonance and
background W boundaries. Values are GeV^-2 per free hit nucleon. This is a
deterministic density integral, separate from native SPP cached/GSL totals.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from . import res_mk as mk,res_mk_projection_geometry as geometry,res_mk_panels as panels


class BinResult(NamedTuple):
    value:object
    topology_regular:object


def integral(parameters,energy,eprime_lower,eprime_upper,cosine_lower,cosine_upper,*,channel,probe,branching,constants=mk.Constants(),resonances=tuple(range(18)),author_code=False,energy_order=12,cosine_order=16,pion_order=24):
    """Integrate d²σ/dEprime dcos(theta_l) over a rectangular outgoing bin.

    Returns the bin cross section and a flag excluding exact physical massive
    root tangencies from ordinary boundary-derivative qualification. This is
    an integral, not a bin average or a per-steradian density.
    """
    for order in (energy_order,cosine_order,pion_order):
        if isinstance(order,bool) or not isinstance(order,int) or order<2:raise ValueError('Quadrature orders must be integers >=2')
    current,_=mk.channel_info(channel,probe);mf=mk.LEPTON_MASSES[abs(probe)] if current=='CC' else 0.
    e=jnp.asarray(energy);m=(constants.proton_mass+constants.neutron_mass)/2
    valid=jnp.isfinite(e)&(e>0)&jnp.all(jnp.isfinite(jnp.array([eprime_lower,eprime_upper,cosine_lower,cosine_upper])))
    valid &= (eprime_lower>=0)&(eprime_upper>=eprime_lower)&(cosine_lower>=-1)&(cosine_upper<=1)&(cosine_upper>=cosine_lower)
    sentinel=mk.density(parameters,20.,1.4,.3,0.,channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,author_code=author_code)
    valid &= jnp.isfinite(sentinel)
    el=jnp.maximum(eprime_lower,mf);eh=jnp.minimum(eprime_upper,e)
    threshold=((m+constants.pion_mass+mf)**2-m*m)/(2*m)
    nonempty=valid&(e>threshold)&(eh>el)&(cosine_upper>cosine_lower)
    en,ew=np.polynomial.legendre.leggauss(energy_order);cn,cw=np.polynomial.legendre.leggauss(cosine_order);pn,pw=np.polynomial.legendre.leggauss(pion_order)
    et=jnp.asarray((en+1)/2);ct=jnp.asarray((cn+1)/2);ew=jnp.asarray(ew);cw=jnp.asarray(cw);pn=jnp.asarray(pn);pw=jnp.asarray(pw)
    def calculate():
        wl,wh,_,_=mk.bounds(e,jnp.asarray(1.3),final_mass=mf,constants=constants)
        wh=jnp.where(parameters['MK-WMax']>=wl,jnp.minimum(wh,parameters['MK-WMax']),wh)
        w_edges=panels.continuous_panels(wl,wh,jnp.array([parameters['MK-NonResBkg-VWmin'],parameters['MK-NonResBkg-VWmax']]),jnp.asarray(constants.masses))
        edges,regular=geometry.energy_panels(e,w_edges,cosine_lower,cosine_upper,mass=m,final_mass=mf,energy_lower=el,energy_upper=eh)
        def at_energy(ep):
            low=jnp.maximum(cosine_lower,geometry.cosine_at_w(e,ep,wl,mass=m,final_mass=mf));high=jnp.minimum(cosine_upper,geometry.cosine_at_w(e,ep,wh,mass=m,final_mass=mf))
            def angular():
                cedges=geometry.cosine_panels(e,ep,w_edges,low,high,mass=m,final_mass=mf)
                def panel(pair):
                    a,b=pair
                    def nonzero():
                        cosine=a+(b-a)*(1-jnp.cos(jnp.pi*ct))/2;weight=(b-a)*jnp.pi*jnp.sin(jnp.pi*ct)*cw/4
                        momentum=jnp.sqrt(ep*ep-mf*mf);q=2*e*(ep-momentum*cosine)-mf*mf;w=jnp.sqrt(m*m+2*m*(e-ep)-q)
                        raw=mk.raw(parameters,e,w[:,None],q[:,None],pn[None,:],channel=channel,probe=probe,branching=branching,constants=constants,resonances=resonances,author_code=author_code)
                        return jnp.dot(weight*2*m*e*momentum/w,raw@pw)
                    return jax.lax.cond(b>a,nonzero,lambda:jnp.asarray(0.))
                return jnp.sum(jax.lax.map(panel,(cedges[:-1],cedges[1:])))
            return jax.lax.cond(high>low,angular,lambda:jnp.asarray(0.))
        def panel(pair):
            a,b=pair
            def nonzero():
                ep=a+(b-a)*(1-jnp.cos(jnp.pi*et))/2;weight=(b-a)*jnp.pi*jnp.sin(jnp.pi*et)*ew/4
                return jnp.dot(weight,jax.lax.map(at_energy,ep))
            return jax.lax.cond(b>a,nonzero,lambda:jnp.asarray(0.))
        return jnp.sum(jax.lax.map(panel,(edges[:-1],edges[1:]))),regular
    value,regular=jax.lax.cond(nonempty,calculate,lambda:(jnp.asarray(0.),jnp.asarray(True)))
    return BinResult(jnp.where(valid,value,jnp.nan),valid&regular)
