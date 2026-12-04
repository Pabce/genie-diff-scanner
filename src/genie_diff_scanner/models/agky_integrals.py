"""Finite-W projections of the explicit AGKY multiplicity histogram.

These dimensionless histogram weights integrated in W are not cross sections.
Integer multiplicity thresholds and the low-multiplicity Wcut remain live.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import agky_kno as agky


def nodes(parameters,w_bounds,*,order=16,constants=agky.Constants()):
    if isinstance(order,bool) or not isinstance(order,int) or order<2:raise ValueError('Positive static Gaussian order >=2 required')
    if len(w_bounds)!=2:raise ValueError('Two W endpoints required')
    lo,hi=map(jnp.asarray,w_bounds)
    valid=jnp.isfinite(lo)&jnp.isfinite(hi)&(lo>=0)&(hi>=lo)
    lower=jnp.where(valid,lo,1.1);upper=jnp.where(valid,hi,1.1)
    thresholds=constants.neutron_mass+jnp.arange(1,18)*constants.pion_mass
    edges=jnp.sort(jnp.clip(jnp.concatenate((jnp.asarray([lower,upper,parameters['Wcut'],
        (constants.proton_mass+constants.neutron_mass)/2+constants.pion_mass]),thresholds)),lower,upper))
    x,w=np.polynomial.legendre.leggauss(order);width=edges[1:]-edges[:-1]
    coordinates=edges[:-1,None]+width[:,None]*jnp.asarray((x+1)/2)
    weights=width[:,None]*jnp.asarray(w/2)
    return coordinates.ravel(),weights.ravel(),valid


def histogram_integral(parameters,w_bounds,*,order=16,constants=agky.Constants(),**options):
    coordinates,weights,valid=nodes(parameters,w_bounds,order=order,constants=constants)
    coordinates=jnp.where(weights!=0,coordinates,1.2)
    values=jax.vmap(lambda w:agky.multiplicity_histogram(parameters,w,constants=constants,**options).values)(coordinates)
    answer=jnp.sum(jnp.where(weights[:,None]!=0,weights[:,None]*values,0.),axis=0)
    valid &= jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values())+tuple(constants))))
    defined=valid&jnp.all(jnp.isfinite(jnp.where(weights[:,None]!=0,values,0.)))
    return jnp.where(defined,answer,jnp.full(17,jnp.nan))
