"""Exact stock LocalFGM vertex reduction for radius-independent point responses."""
from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp

from . import nuclear_binding_domain
from . import nuclear_general as nuclear
from . import nuclear_vertex_cdf as vertex


class CellMass(NamedTuple):
    value: object
    valid: object
    derivative_boundary: object


@dataclass(frozen=True)
class StockVertexLaw:
    """Prepared inverse-bin-normalization CDF and the finite-empty atom."""
    target: object
    r0: object
    method: str
    hbarc: object
    order: int
    fills: object
    squared_fills: object
    normalization: object
    shell_cdf: object
    shell_integral: object
    valid: object
    boundary: object

    def _cdf(self,kf):
        return vertex.pauli_probability(kf,self.r0,self.target,method=self.method,
                                        hbarc=self.hbarc,order=self.order)

    def _continuous_cdf(self,kf,mass):
        lower = self.fills[0]
        index = jnp.clip(jnp.searchsorted(self.fills,kf,side='right')-1,0,self.fills.size-1)
        residual = mass.value-self.shell_cdf[index]
        value = self.shell_integral[index] + residual/self.normalization[index]
        return CellMass(jnp.where(kf>lower,value,0.),mass.valid,
                        mass.derivative_boundary|(kf==self.fills[index]))

    def interval(self, bin_index, lower, upper):
        """Joint mass of a generated histogram bin and an allowed kF interval.

        Index 0 is the finite-empty sampler atom at p=0. Positive indices use
        actual ROOT bins. Uniform p within the positive bin is independent of
        where the radius lies inside the surviving Fermi interval.
        """
        bin_index = jnp.asarray(bin_index)
        index = jnp.maximum(bin_index-1,0)
        atom = bin_index==0
        low = jnp.where(atom,lower,jnp.maximum(lower,self.fills[index]))
        high = jnp.where(atom,jnp.minimum(upper,self.fills[0]),upper)
        occupied = high>low
        safe_high = jnp.maximum(low,high)
        actual_low,actual_high=self._cdf(low),self._cdf(safe_high)
        left = self._continuous_cdf(low,actual_low)
        right = self._continuous_cdf(safe_high,actual_high)
        atom_mass=actual_high.value-actual_low.value
        regular_mass=self.squared_fills[index]*(right.value-left.value)
        mass=jnp.where(occupied,jnp.maximum(jnp.where(atom,atom_mass,regular_mass),0.),0.)
        valid=(self.valid & jnp.where(atom,actual_low.valid&actual_high.valid,left.valid&right.valid)
               &(bin_index>=0)&(bin_index<=self.fills.size)&jnp.isfinite(mass))
        # A fill start introduced by max is fixed with the bin. It does
        # not constitute a live support contact unless the physical edge ties.
        lower_tie = (lower==self.fills[index]) & ~atom
        upper_tie = (upper==self.fills[0]) & atom
        real_tie = (actual_low.derivative_boundary|actual_high.derivative_boundary) | (
            (~atom & ((left.derivative_boundary & (low==lower))|right.derivative_boundary))
            | lower_tie | upper_tie | (high==low))
        return CellMass(jnp.where(valid,mass,jnp.nan),valid,self.boundary|real_tie)


def prepare(child,r0,*,method='density',hbarc=.19732698040000002,order=24):
    """Bind a constant-removal, no-SRC accepted LocalFGM state law."""
    if child.selection.algorithm.name!='genie::LocalFGM' or child.flags['momentum_dependent']:
        raise ValueError('Stock LocalFGM vertex reduction requires constant removal')
    params=child.parameters
    p=params.momentum
    end=r0*child.target.a**(1/3)*(3 if method=='density' else 1)
    support=nuclear_binding_domain.local_constant_momentum_support(child,end,hbarc=hbarc)
    fills=nuclear._native_fill_grid(jnp.asarray(p.pmax),child.spec)[1:]
    amplitudes=jnp.where(fills<p.pmax,fills*fills,0.)
    normalization=jnp.cumsum(amplitudes)
    cdf=vertex.pauli_probability(fills,r0,child.target,method=method,hbarc=hbarc,order=order)
    shell_mass=jnp.diff(cdf.value)
    weighted=shell_mass/jnp.where(normalization[:-1]>0.,normalization[:-1],1.)
    integral=jnp.concatenate((jnp.zeros(1),jnp.cumsum(weighted)))
    valid=(support.valid&(p.src_fraction==0.)&jnp.all(cdf.valid)&
           jnp.all(normalization>0.)&jnp.all(jnp.isfinite(integral)))
    return StockVertexLaw(child.target,r0,method,hbarc,order,fills,amplitudes,normalization,
        cdf.value,integral,valid,jnp.any(cdf.derivative_boundary))


def symmetric_lindhard_lower(omega, transfer, mass, tolerance):
    """Fermi threshold for the linked imaginary-Lindhard veto at equal counts."""
    space=(transfer-omega)*(transfer+omega)
    active=(omega>0.)&(space>0.)&(mass>0.)&(tolerance>=0.)
    safe_space=jnp.where(active,space,1.)
    reduced=(transfer*jnp.sqrt(1.+4.*mass*mass/safe_space)-omega)/2.
    reduced-=2.*jnp.pi*tolerance*transfer/jnp.where(mass>0.,mass*mass,1.)
    positive=active&(reduced>mass)
    p=jnp.sqrt(jnp.where(positive,(reduced-mass)*(reduced+mass),1.))
    return jnp.where(active,jnp.where(positive,p,0.),jnp.nan)
