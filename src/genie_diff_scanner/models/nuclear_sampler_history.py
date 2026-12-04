"""Finite NewQEL estimator weights for verified spectral input laws."""
from typing import NamedTuple

import jax.numpy as jnp


# Controls.h fixes kRjMaxIterations=1000. The source tests niter > 1000
# before increment and draw, so the accepted sampler gets 1001 attempts.
SF1D_PROPOSALS = 1001
SF2D_PROPOSALS = 1001


class StateMixture(NamedTuple):
    exhaustion: object
    stale: object
    accepted: object
    valid: object


def _log_exprel(x):
    """Stable log(expm1(x)/x) on the nonpositive real axis."""
    near_zero = jnp.abs(x) < 1e-3
    regular = jnp.where(near_zero, -1., x)
    direct = jnp.log(jnp.expm1(regular)/regular)
    small = jnp.where(near_zero,x,0.)
    return jnp.where(near_zero, small/2 + small**2/24 - small**4/2880, direct)


class ProposalAcceptance(NamedTuple):
    probability: object
    valid: object
    normalization: object


def sf2d_proposal_acceptance(grid):
    """Native SpectralFunc probability per uniform (p,w,height) attempt."""
    from .nuclear_spectral import Grid

    if not isinstance(grid,Grid):
        raise TypeError('Verified triangular SpectralFunc grid required')
    pd,wd = jnp.diff(grid.momentum),jnp.diff(grid.removal)
    density=grid.density
    d00,d01,d10,d11=density[:-1,:-1],density[:-1,1:],density[1:,:-1],density[1:,1:]
    shared=jnp.where(grid.diagonals,d00+d11,d01+d10)
    area=pd[:,None]*wd[None,:]
    normalization=jnp.sum(area*(d00+d01+d10+d11+shared)/6)
    envelope=1.1*jnp.max(density)*jnp.sum(area)
    valid=(jnp.all(pd>0.)&jnp.all(wd>0.)&jnp.all(jnp.isfinite(density)&(density>=0.))
           &jnp.isfinite(normalization)&jnp.isfinite(envelope)&(envelope>=0.))
    probability=normalization/jnp.where(envelope>0.,envelope,1.)
    valid &= (probability>=0.)&(probability<=1.)
    return ProposalAcceptance(jnp.where(valid,probability,jnp.nan),valid,
                              jnp.where(valid,normalization,jnp.nan))


def sf1d_state_mixture(proposal_acceptance, num_throws, *, above_cutoff=False):
    """Weights of accepted draws and the caller-supplied prior model state.

    With radius-independent proposal acceptance a, exhaustion leaves the
    preceding model state unchanged with probability f=(1-a)^1001. At each
    throw i the supplied initial state retains weight f^i, even if its value
    happens to equal an accepted draw. NewQEL averages those per-throw weights.
    Above the influence cutoff it calls GenerateNucleon once, then resets p.
    """
    return _state_mixture(proposal_acceptance,num_throws,SF1D_PROPOSALS,above_cutoff)


def sf2d_state_mixture(proposal_acceptance, num_throws, *, above_cutoff=False):
    """SpectralFunc has the same retry count and stale-state return as SF1d."""
    return _state_mixture(proposal_acceptance,num_throws,SF2D_PROPOSALS,above_cutoff)


def _state_mixture(proposal_acceptance,num_throws,attempts,above_cutoff):
    if type(num_throws) is not int or num_throws <= 0:
        raise ValueError('Native NumNucleonThrows must be a positive integer')
    if type(above_cutoff) is not bool:
        raise TypeError('The owning cutoff route must be explicit')
    a = jnp.asarray(proposal_acceptance)
    valid = jnp.isfinite(a) & (a>=0.) & (a<=1.)
    exact_success = a==1.
    log_f = attempts*jnp.log1p(-jnp.where(valid & ~exact_success,a,0.))
    count = 1 if above_cutoff else num_throws
    log_stale = log_f+(_log_exprel(count*log_f)-_log_exprel(log_f))
    exhaustion = jnp.where(exact_success,0.,jnp.exp(log_f))
    stale = jnp.where(exact_success,0.,jnp.exp(log_stale))
    accepted = jnp.where(exact_success,1.,-jnp.expm1(log_stale))
    return StateMixture(*(jnp.where(valid,value,jnp.nan)
                          for value in (exhaustion,stale,accepted)),valid)
