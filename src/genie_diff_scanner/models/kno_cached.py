"""Developing live general KNO cache; native qualification is pending.

The native restart may retain up to299 leading nodes before its300-node grid.
Padding only isolates unused linear-system rows; it does not alter active knots.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from . import agky_kno,dis_join
from genie_diff_scanner.core import Current


class Cache(NamedTuple):
    spline:dis_join.Spline
    count:jax.Array
    restart_index:jax.Array
    has_positive:jax.Array
    defined:jax.Array


def build(parameters,hadronizer_parameters,*,probe_pdg,hit_pdg,current,
          multiplicity_cap=None,constants=agky_kno.Constants()):
    """Native moving cache and restart topology, recomputed inside AD."""
    if set(parameters)!={'Wcut','NRB-EM-XSecScale'}:raise ValueError('Explicit join parameter closure required')
    agky_kno.species(probe_pdg,hit_pdg,current)
    low=constants.neutron_mass+constants.pion_mass+.001;high=parameters['Wcut']+.1
    base=low+jnp.arange(300)*(high-low)/299
    def reduction(w):
        h=agky_kno.multiplicity_histogram(hadronizer_parameters,w,probe_pdg=probe_pdg,
            hit_pdg=hit_pdg,current=current,multiplicity_cap=multiplicity_cap,constants=constants)
        return jnp.where(h.has_histogram,jnp.sum(h.values),1.)
    original=jax.vmap(reduction)(base);positive=original>0;has_positive=jnp.any(positive)
    first=jnp.where(has_positive,jnp.argmax(positive),0)
    # A last-node restart repeats the same abscissa300 times. Native std::map
    # insertion deduplicates these, retaining exactly the original300 nodes.
    leading=jnp.where(first<299,first,0)
    count=300+leading;index=jnp.arange(599);restart=base[first]
    # When no positive node exists, the original grid is retained. Otherwise
    # the first positive node becomes index0 of the restarted300-node grid.
    start=jnp.where(has_positive&(first<299),restart,low)
    x=jnp.where(index<leading,low+index*(high-low)/299,start+(index-leading)*(high-start)/299)
    active=index<count
    y=jax.vmap(reduction)(jnp.where(active,x,1.2));y=jnp.where(active,y,0.)
    h=jnp.diff(x);row=jnp.arange(597);node=row+1
    rhs=6*((y[node+1]-y[node])/h[node]-(y[node]-y[node-1])/h[node-1])
    diag=2*(h[node-1]+h[node]);lower=h[node-1];upper=h[node]
    left_diag=(h[0]+h[1])*(2+h[0]/h[1]);left_upper=h[1]-h[0]**2/h[1]
    last=count-3;hp=h[count-3];hl=h[count-2]
    right_diag=(hp+hl)*(2+hl/hp);right_lower=hp-hl**2/hp
    diag=jnp.where(row==0,left_diag,jnp.where(row==last,right_diag,diag))
    lower=jnp.where(row==last,right_lower,lower);upper=jnp.where(row==0,left_upper,upper)
    diag=jnp.where(row<=last,diag,1.);rhs=jnp.where(row<=last,rhs,0.)
    lower=jnp.where((row>0)&(row<=last),lower,0.);upper=jnp.where(row<last,upper,0.)
    interior=jax.lax.linalg.tridiagonal_solve(lower,diag,upper,rhs[:,None])[:,0]
    first_second=((h[0]+h[1])*interior[0]-h[0]*interior[1])/h[1]
    last_second=((hp+hl)*interior[last]-hl*interior[last-1])/hp
    second=jnp.concatenate((jnp.reshape(first_second,(1,)),interior,jnp.zeros(1)))
    second=second.at[count-1].set(last_second)
    defined=(high>low)&jnp.all(jnp.isfinite(original))&jnp.all(jnp.where(active,jnp.isfinite(y),True))
    defined &= jnp.all(jnp.where(jnp.arange(598)<count-1,h>0,True))
    defined &= jnp.all(jnp.isfinite(jnp.asarray(tuple(parameters.values()))))
    return Cache(dis_join.Spline(x,y,second),count,first,has_positive,defined)


def evaluate(cache,parameters,energy,x,y,*,nucleon_mass,current,constants=agky_kno.Constants()):
    """Native spline reduction with the outer PDG-mass W join."""
    if current not in (Current.EM,Current.CC,Current.NC):raise ValueError('Unsupported current')
    w=jnp.sqrt(jnp.maximum(0.,nucleon_mass*nucleon_mass+2*nucleon_mass*energy*y*(1-x)))
    low=constants.neutron_mass+constants.pion_mass+.001
    reduction=spline_value(cache,w)
    if current==Current.EM:reduction*=parameters['NRB-EM-XSecScale']
    value=jnp.where(w<=low,0.,jnp.where(w<parameters['Wcut'],reduction,1.))
    inside=(w>low)&(w<parameters['Wcut'])
    return jnp.where((~inside)|cache.defined,value,jnp.nan)


def spline_value(cache,w):
    """Literal native Spline::Evaluate, including its asymmetric zero branch.

    Native negative spline values are logged but retained. With only the right
    neighbor zero, native code returns left_value*t (not left_value*(1-t)).
    These details differ from the positive-only retained C12 helper contract.
    """
    s=cache.spline
    i=jnp.clip(jnp.searchsorted(s.x,w,side='left')-1,0,cache.count-2)
    h=s.x[i+1]-s.x[i];t=(w-s.x[i])/h;a=1-t
    cubic=a*s.y[i]+t*s.y[i+1]+((a**3-a)*s.second[i]+(t**3-t)*s.second[i+1])*h*h/6
    eps=.001*jnp.finfo(jnp.float64).eps
    left=jnp.abs(s.y[i])<eps;right=jnp.abs(s.y[i+1])<eps
    linear=jnp.where(left,s.y[i+1],s.y[i])*t
    value=jnp.where(left&right,0.,jnp.where(left|right,linear,cubic))
    # At either endpoint native closest-neighbor lookup returns the same knot.
    value=jnp.where(w==s.x[0],jnp.where(jnp.abs(s.y[0])<eps,0.,s.y[0]),value)
    end=cache.count-1
    value=jnp.where(w==s.x[end],jnp.where(jnp.abs(s.y[end])<eps,0.,s.y[end]),value)
    return jnp.where((w>=s.x[0])&(w<=s.x[end]),value,0.)
