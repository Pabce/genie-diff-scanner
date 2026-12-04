"""Nieves owner with explicit finite-retry spectral model state."""
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..core.contracts import Status
from . import nuclear_nieves_total as total
from . import nuclear_sampler_history as history
from . import nuclear_spectral1d_sampler as sf1d


class HistoryExpectation(NamedTuple):
    prediction: object
    mixture: history.StateMixture


def sf1d_finite_expectation(parameters, template, spec, energy, *, child, **options):
    """Expected native estimator for one supplied pre-call SF1d model state."""
    if child.selection.algorithm.name!='genie::SpectralFunc1d':
        raise ValueError('Resolve an SF1d generation child')
    return spectral_finite_expectation(parameters,template,spec,energy,child=child,**options)


def spectral_finite_expectation(parameters, template, spec, energy, *,
                               prior_momentum, prior_removal, num_throws, child, assets,
                               controls=total.Controls(), config=total.NativeConfig(),
                               rule=total.Rule(), _ordinary_binding_invalid=False, **options):
    """Expected native estimator conditional on successful vertex generation.

    A failed spectral proposal sequence retains exactly the supplied prior
    state when no earlier throw succeeded. Every ordinary throw uses a fresh
    vertex and reconstructs the medium fields there. Above the influence
    cutoff one draw occurs at radius 0 and momentum is overwritten.
    """
    family=child.selection.algorithm.name
    if not config.average_over_nucleons or spec.target.a<=1 or family not in (
            'genie::SpectralFunc','genie::SpectralFunc1d'):
        raise ValueError('Select an averaged nuclear owner with a resolved spectral child')
    missing=getattr(child,'flags',{}).get('native_missing_target_reset',False)
    if not missing and family=='genie::SpectralFunc1d' and not isinstance(assets,sf1d.Assets):
        raise TypeError('Prepare verified SF1d sampler assets')
    if 'fixed_radius' in options or '_radial_part' in options:
        raise TypeError('Use the native full vertex law with the finite estimator')
    prior = jnp.asarray(prior_momentum)
    prior_removal = jnp.asarray(prior_removal)
    if prior.shape!=(3,) or prior_removal.ndim:
        raise ValueError('Supply one pre-call model momentum vector and scalar removal')
    if missing:
        # The native false-return path clears both held fields before making
        # any proposal. All estimator weight therefore follows the reset atom.
        proposal = history.ProposalAcceptance(jnp.asarray(1.),jnp.asarray(True),jnp.asarray(0.))
    elif family=='genie::SpectralFunc':
        proposal = history.sf2d_proposal_acceptance(assets)
    else:
        proposal = sf1d.proposal_acceptance(assets,child.parameters,child.spec)
    weights=(history.sf2d_state_mixture if family=='genie::SpectralFunc' else history.sf1d_state_mixture)
    below = weights(proposal.probability,num_throws)
    above = weights(proposal.probability,num_throws,above_cutoff=True)
    over = energy>controls.influence_cutoff
    mixture = jax.tree.map(lambda x,y:jnp.where(over,y,x),below,above)
    valid = (proposal.valid & mixture.valid & jnp.all(jnp.isfinite(prior)) &
             jnp.isfinite(prior_removal) & jnp.isfinite(energy) & (energy>0.) &
             jnp.isfinite(controls.influence_cutoff))
    held = replace(config,average_over_nucleons=False)
    if options.get('endpoint_vertex_derivative',False):
        raise NotImplementedError('Finite-owner raw operators differentiate both vertex rules directly')

    def prior_at_radius(radius, momentum):
        initial = template._replace(momentum=momentum,removal=prior_removal)
        return total.integral(parameters,initial,spec,energy,child=child,
            controls=controls,config=held,rule=rule,fixed_radius=radius,**options)

    def prior_below():
        mi = total._mass(spec,options.get('initial_mass'),'initial')
        vertex = total.generated_vertex_rule(child,controls,config,rule,mi)
        def evaluate(sample):
            r,w = sample
            return jax.lax.cond(w>0.,lambda:prior_at_radius(r,prior),zero)
        rows = jax.lax.map(jax.checkpoint(evaluate),(vertex.radius,vertex.weights))
        result = total._collapse(vertex.weights,rows)
        success = result.value_status[0]!=Status.INVALID_INPUT
        return total._status(result.values[0],vertex.valid & success,result.value_status[0],
            vertex.derivative_boundary | (result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))

    def stale():
        return jax.lax.cond(over,lambda:prior_at_radius(jnp.asarray(0.),jnp.zeros_like(prior)),
                            prior_below)

    def fresh():
        return total.integral(parameters,template,spec,energy,child=child,assets=assets,
                              controls=controls,config=config,rule=rule,
                              _ordinary_binding_invalid=_ordinary_binding_invalid,**options)

    def zero():
        return total._status(jnp.asarray(0.),jnp.asarray(True))

    def combine():
        retained = jax.lax.cond(mixture.stale>0.,stale,zero)
        generated = jax.lax.cond(mixture.accepted>0.,fresh,zero)
        pair = jax.tree.map(lambda a,b:jnp.stack((a,b)),retained,generated)
        result = total._collapse(jnp.stack((mixture.stale,mixture.accepted)),pair)
        okay = result.value_status[0]!=Status.INVALID_INPUT
        boundary = ((energy==controls.influence_cutoff) |
            (result.gradient_status[0]==Status.UNDEFINED_DERIVATIVE))
        return total._status(result.values[0],okay,result.value_status[0],boundary)

    result = jax.lax.cond(valid,combine,
        lambda:total._status(jnp.asarray(jnp.nan),jnp.asarray(False)))
    return HistoryExpectation(result,mixture)
