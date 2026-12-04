"""Unqualified massless APFEL PDF rotations, convolution and accessors.

Inputs are explicit live PDF/operator arrays. This module does not generate
coefficients, select PDFs or close an HEDIS NLO observable. Its intended fresh
QCD equal-scale profile preserves the physical/evolution/physical/evolution
rotation chain, displacement-then-basis summation and per-component cutoff.
Native fixtures, derivatives and isolated execution are still pending.
"""
from fractions import Fraction
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .apfel_grid import joined_weight


def _inverse_integer_matrix():
    # Source PDFevQCD2phys uses this integer matrix divided by120.
    matrix=[[0]*13 for _ in range(13)]
    matrix[6][1]=120
    pdgs=(2,1,3,4,5,6)
    for i,pdg in enumerate(pdgs,1):
        r=[Fraction(0)]*6
        for k in range(2,7):
            if i==k:r[k-1]=Fraction(-1,k)
            elif i<k:r[k-1]=Fraction(1,k*(k-1))
        for sign in (-1,1):
            row=matrix[6+sign*pdg]
            row[0]=10
            row[2]=10*sign
            for k in range(2,7):
                value=60*r[k-1]
                assert value.denominator==1
                row[k+1]=int(value)*sign
                row[k+6]=int(value)
    return tuple(tuple(row) for row in matrix)


_INVERSE=_inverse_integer_matrix()


def physical_to_evolution(physical, photon=0.):
    """Last-axis PDG(-6..6) x*f → basis(photon,S,g,V,V3..V35,T3..T35)."""
    physical=jnp.asarray(physical)
    if physical.ndim<1 or physical.shape[-1]!=13:
        raise ValueError('Physical flavor axis must be PDG -6..6')
    plus={i:physical[...,6+i]+physical[...,6-i] for i in range(1,7)}
    minus={i:physical[...,6+i]-physical[...,6-i] for i in range(1,7)}
    singlet=jnp.zeros_like(physical[...,0]);valence=jnp.zeros_like(singlet)
    for i in range(1,7):
        singlet=singlet+plus[i]
        valence=valence+minus[i]
    generators=[]
    for terms in (minus,plus):
        ordered=[terms[i] for i in (2,1,3,4,5,6)]
        for k in range(2,7):
            prefix=ordered[0]
            for i in range(1,k-1):prefix=prefix+ordered[i]
            generators.append(prefix-(k-1)*ordered[k-1])
    photon=jnp.broadcast_to(jnp.asarray(photon),singlet.shape)
    result=jnp.stack((photon,singlet,physical[...,6],valence,*generators),axis=-1)
    valid=jnp.all(jnp.isfinite(physical),axis=-1)&jnp.isfinite(photon)
    return jnp.where(valid[...,None],result,jnp.nan)


def evolution_to_physical(evolution):
    """Literal13-column inverse rotation, preserving native accumulation order."""
    evolution=jnp.asarray(evolution)
    if evolution.ndim<1 or evolution.shape[-1]!=14:
        raise ValueError('Evolution basis must contain indices0..13')
    matrix=jnp.asarray(_INVERSE,dtype=jnp.float64)/120.
    def add(total,j):
        return total+matrix[:,j]*evolution[...,j+1,None],None
    result=jax.lax.scan(add,jnp.zeros(evolution.shape[:-1]+(13,)),jnp.arange(13))[0]
    valid=jnp.all(jnp.isfinite(evolution),axis=-1)
    return jnp.where(valid[...,None],result,jnp.nan)


def equal_scale_basis(physical, photon=0.):
    """The three native rotations for the declared fresh equal-scale QCD path."""
    return physical_to_evolution(evolution_to_physical(physical_to_evolution(physical,photon)),photon)


def convolve(operators,evolution):
    """[N,4,14,3] first-row operators × [N,14] evolution PDFs → [N,4,3].

    N includes the physical x=1 knot and explicit terminal coefficient slot.
    Operators are widened to double; their storage policy belongs to the caller.
    No gluon/quark threshold or component clipping is silently applied here.
    """
    operators,evolution=jnp.asarray(operators,dtype=jnp.float64),jnp.asarray(evolution,dtype=jnp.float64)
    if operators.ndim!=4 or operators.shape[1:]!=(4,14,3):
        raise ValueError('Operator axes must be[N,4,14,3]')
    n=len(operators)
    if evolution.shape!=(n,14) or n<1:
        raise ValueError('Evolution PDFs must have matching[N,14] shape')
    nodes=jnp.arange(n)
    def add(index,total):
        displacement=index//14;basis=index%14
        shifted=nodes+displacement
        pdf=evolution[jnp.minimum(shifted,n-1),basis]
        contribution=operators[displacement,:,basis,:][None,:,:]*pdf[:,None,None]
        return total+jnp.where((shifted<n)[:,None,None],contribution,0.)
    result=jax.lax.fori_loop(0,n*14,add,jnp.zeros((n,4,3),dtype=jnp.float64))
    valid=jnp.all(jnp.isfinite(operators))&jnp.all(jnp.isfinite(evolution))
    return jnp.where(valid,result,jnp.nan)


def join(subgrids,topology):
    """Copy physical SF rows at the already selected APFEL transition points."""
    if len(subgrids)!=3:
        raise ValueError('Three HEDIS internal grids required')
    for array,n in zip(subgrids,topology.intervals):
        if array.shape!=(n+1,4,3):
            raise ValueError('Each physical SF grid must have[nin+1,4,3] shape')
    return jnp.concatenate(tuple(a[:count] for a,count in zip(subgrids,topology.join_counts)))


class Components(NamedTuple):
    value: object
    uncut: object
    valid: object
    gradient_defined: object


def interpolate(joined_sf,grid,x):
    """Native component accessors, including tiny domain clamp and1e-14 floor.

    This raw numerical profile has no general accuracy or gradient certificate;
    ``gradient_defined`` only reports structural topology/clamp/cutoff exclusions.
    """
    joined_sf=jnp.asarray(joined_sf);x=jnp.asarray(x)
    n=len(grid.joined)-6
    if joined_sf.shape!=(n+1,4,3):
        raise ValueError('Joined SF table and grid dimensions differ')
    valid=grid.valid&jnp.all(jnp.isfinite(joined_sf))&jnp.isfinite(x)
    valid=valid&(x>=grid.joined[0]-1e-10)&(x<=1+1e-10)
    query=jnp.clip(x,grid.joined[0],1.)
    def add(total,beta):
        return total+joined_weight(grid.joined,5,beta,query)[...,None,None]*joined_sf[beta],None
    raw=jax.lax.scan(add,jnp.zeros(x.shape+(4,3)),jnp.arange(n+1))[0]
    valid=valid&jnp.all(jnp.isfinite(raw),axis=(-2,-1))
    value=jnp.where(jnp.abs(raw)<=1e-14,0.,raw)
    knot_margin=jnp.min(jnp.abs(query[...,None]-grid.joined[:n+1]),axis=-1)
    away_from_knots=knot_margin>128*jnp.finfo(jnp.float64).eps*jnp.abs(query)
    smooth=(grid.gradient_defined&(x>grid.joined[0])&(x<1.)
            &jnp.all(jnp.abs(jnp.abs(raw)-1e-14)>128*jnp.finfo(jnp.float64).eps*1e-14,axis=(-2,-1)))
    return Components(jnp.where(valid[...,None,None],value,jnp.nan),
                      jnp.where(valid[...,None,None],raw,jnp.nan),valid,valid&smooth&away_from_knots)


def total_components(components):
    """Public accessor sum of four separately clipped components, not h7."""
    values=jnp.asarray(components)
    if values.shape[-2:]!=(4,3):
        raise ValueError('Four components and three structure functions required')
    return ((values[...,0,:]+values[...,1,:])+values[...,2,:])+values[...,3,:]
