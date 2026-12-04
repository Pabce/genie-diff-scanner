"""Pure JAX preparation of the stock SRC0 finite vertex/bin source.

The source retains the native fill grid and every canonical vertex, including
the atom where the finite-fill histogram is empty.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from genie_diff_scanner.models import nuclear_general as nuclear
from genie_diff_scanner.models import nuclear_measure as measure
from genie_diff_scanner.models import nuclear_nieves_local_coulomb as coulomb


class StockSource(NamedTuple):
    radius: object
    vertex_weight: object
    squared_fills: object
    last_fill: object
    squared_normalization: object
    atom_weight: object
    valid: object


class Panel(NamedTuple):
    radius: object
    weight: object
    mass: object
    source_atoms: object
    moment_error: object
    valid: object


def prepare(child,controls,config,mass,*,front_shells,order,front_order):
    if child.selection.algorithm.name!='genie::LocalFGM' or child.flags['momentum_dependent']:
        raise ValueError('Stock constant-removal LocalFGM source required')
    law=coulomb.correction_vertex_rule(child,controls,config,mass,
        front_shells=front_shells,order=order,front_order=front_order)
    p=child.parameters.momentum
    fills=nuclear._native_fill_grid(jnp.asarray(p.pmax),child.spec)
    squared=jnp.where(fills<p.pmax,fills*fills,0.)
    cumulative=jnp.cumsum(squared)
    kf=nuclear.local_fermi_momentum(law.radius,child.target,hbarc=controls.coulomb_parameters.hbarc)
    last=jnp.clip(jnp.searchsorted(fills,kf,side='right')-1,0,child.spec.nbins-1)
    norm=cumulative[last]
    arithmetic=nuclear.local_histogram_arithmetic_valid(kf)
    coefficient=3./jnp.where(arithmetic,kf,1.)**3
    regular=arithmetic&jnp.isfinite(coefficient)&(coefficient>0.)
    params=jnp.asarray(p)
    valid=(law.valid&jnp.all(jnp.where(law.weights>0.,regular,True))
        &jnp.all(jnp.isfinite(params))&(p.src_fraction==0.)&(p.cutoff<=p.pmax)
        &(p.pmax>0.)&(jnp.floor(1000*p.pmax)==child.spec.nbins)
        &jnp.isfinite(child.parameters.removal)&(child.parameters.removal>=0.))
    atom=jnp.where(norm==0.,law.weights,0.)
    return StockSource(law.radius,law.weights,squared,last,norm,atom,valid)


def bin_weights(source,index):
    """Unconditioned joint mass of an actual ROOT bin at every vertex."""
    regular=(index>=0)&(index<source.squared_fills.size)
    index=jnp.clip(index,0,source.squared_fills.size-1)
    weight=source.vertex_weight*jnp.where((index<=source.last_fill)&(source.squared_normalization>0.),
        source.squared_fills[index]/jnp.where(source.squared_normalization>0.,source.squared_normalization,1.),0.)
    return jnp.where(source.valid&regular,weight,jnp.nan)


def compress_panel(source,index,lower,upper,*,order):
    """Compress one half-open interval; preserve exact atoms when count<=order."""
    if type(order)is not int or order<2:raise ValueError('Static Gaussian order>=2 required')
    original=bin_weights(source,index)
    weights=jnp.where((source.radius>=lower)&(source.radius<upper),original,0.)
    active=weights>0.;count=jnp.sum(active);mass=jnp.sum(weights)
    valid=source.valid&jnp.isfinite(lower)&jnp.isfinite(upper)&(upper>lower)
    def empty(_):
        return Panel(jnp.zeros(order),jnp.zeros(order),mass,count,jnp.asarray(0.),valid)
    def positive(_):
        lo=jnp.min(jnp.where(active,source.radius,jnp.inf))
        hi=jnp.max(jnp.where(active,source.radius,-jnp.inf))
        def exact(_):
            indices=jnp.nonzero(active,size=order,fill_value=0)[0]
            chosen=jnp.arange(order)<count
            return source.radius[indices],jnp.where(chosen,weights[indices],0.),jnp.asarray(True)
        def gaussian(_):
            rule=measure.gaussian_rule_from_measure(source.radius,weights,lo,hi,order)
            return rule.nodes,rule.weights*mass,rule.valid
        nodes,compressed,good=jax.lax.cond(count<=order,exact,gaussian,None)
        span=jnp.where(hi>lo,hi-lo,1.)
        x=jnp.where(active,2*(source.radius-lo)/span-1.,0.)
        y=jnp.where(compressed>0.,2*(nodes-lo)/span-1.,0.)
        powers=jnp.arange(2*order)
        original_moments=jnp.sum(weights[:,None]*x[:,None]**powers,axis=0)/mass
        reduced_moments=jnp.sum(compressed[:,None]*y[:,None]**powers,axis=0)/mass
        error=jnp.max(jnp.abs(original_moments-reduced_moments))
        good=(valid&good&jnp.isfinite(error)&(error<3e-11)
              &jnp.all(jnp.isfinite(compressed)&(compressed>=0.)))
        return Panel(nodes,compressed,mass,count,error,good)
    return jax.lax.cond(count==0,empty,positive,None)
