"""Expected finite NewQEL estimator with explicit spectral model-state history."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import nuclear_qel_general as general
from . import nuclear_sampler_history as history
from . import nuclear_spectral1d_sampler as sampler
from ..core.contracts import Status


class HistoryExpectation(NamedTuple):
    prediction: object
    mixture: history.StateMixture

    @property
    def total(self):
        return self.prediction.total


def spectral_finite_expectation(parameters,child,medium,spec,energy,*,prior_momentum,
                            prior_removal,num_throws,assets,prior_collinear=False,
                            controls=general.Controls(),config=general.NativeConfig(),
                            rule=general.Rule(),selected_nuclear_fields=None,
                            ordinary_binding_invalid=False,**options):
    """Mean finite estimator conditional on the native call completing.

    The vertex generator throws after 1000 rejected proposals; no numerical
    estimator is returned on that path. Its accepted radial law conditions on
    vertex success. This is not an unconditional mean with failed calls set
    to zero, nor a prediction for a particular random sequence.

    On exhaustion both spectral models leave previous nuclear p,w unchanged. With
    radius-independent proposal acceptance, its expected finite mean is the
    accepted-law response plus an explicit initial-state contribution. The
    latter still sees each newly drawn vertex. Above the influence cutoff the
    source makes one draw and then resets momentum alone. A native target
    without an asset resets both fields before returning false; that is a
    fresh zero-state response, not stale memory or a successful sampler draw.
    Missing bytes for a supported target remain an input failure.

    The prior is the selected spectral child state, not an unrelated last state of
    an owning NuclearModelMap. It is an input, never silently assumed to be the fresh native
    object's state. Scalar XML derivatives may use prior_collinear=True only
    when that supplied vector stays on the beam axis for all perturbations.
    Values and AD remain unqualified pending paired/native checks.
    """
    name=child.selection.algorithm.name
    if name not in ('genie::SpectralFunc1d','genie::SpectralFunc'):
        raise ValueError('This finite-history law requires a native spectral model')
    if not config.average_over_nucleons:
        raise ValueError('Held-state calls use the ordinary non-averaged interface')
    if type(prior_collinear) is not bool:
        raise TypeError('Prior collinearity must be an explicit fixed-state contract')
    if any(key.startswith('_') for key in options):
        raise ValueError('Finite-history expectations cannot receive private rule slices')
    momentum=jnp.asarray(prior_momentum,dtype=jnp.float64)
    removal=jnp.asarray(prior_removal,dtype=jnp.float64)
    if momentum.shape!=(3,) or removal.ndim:
        raise ValueError('Prior state requires momentum[3] and scalar removal')
    if type(num_throws) is not int or num_throws<=0:
        raise ValueError('Native NumNucleonThrows must be a positive integer')
    if getattr(child,'flags',{}).get('native_missing_target_reset',False):
        valid=jnp.all(jnp.isfinite(momentum))&jnp.isfinite(removal)
        result=general.integral(parameters,child,medium,spec,energy,controls=controls,
            config=config,rule=rule,assets=None,
            _selected_nuclear_fields=selected_nuclear_fields,**options)
        result=result._replace(values=jnp.where(valid,result.values,jnp.nan),
            value_status=jnp.where(valid,result.value_status,Status.INVALID_INPUT),
            gradient_status=jnp.where(valid,result.gradient_status,Status.INVALID_INPUT))
        # "accepted" denotes the fresh-response coefficient in this algebra.
        # The explicit child flag records that GenerateNucleon returned false.
        mixture=history.StateMixture(jnp.asarray(0.),jnp.asarray(0.),jnp.asarray(1.),valid)
        return HistoryExpectation(result,mixture)
    proposal=(sampler.proposal_acceptance(assets,child.parameters,child.spec)
              if name=='genie::SpectralFunc1d' else history.sf2d_proposal_acceptance(assets))
    weights=history.sf1d_state_mixture if name=='genie::SpectralFunc1d' else history.sf2d_state_mixture
    ordinary=weights(proposal.probability,num_throws)
    cutoff=weights(proposal.probability,num_throws,above_cutoff=True)
    mixture=jax.lax.cond(energy>controls.influence_cutoff,lambda:cutoff,lambda:ordinary)
    valid=proposal.valid&mixture.valid&jnp.all(jnp.isfinite(momentum))&jnp.isfinite(removal)

    def response(which):
        def accepted():
            return general.integral(parameters,child,medium,spec,energy,controls=controls,
                config=config,rule=rule,assets=assets,
                _ordinary_binding_invalid=ordinary_binding_invalid,
                _selected_nuclear_fields=selected_nuclear_fields,**options)
        def prior():
            return general.integral(parameters,child,medium,spec,energy,controls=controls,
                config=config,rule=rule,assets=assets,_prior_momentum=momentum,
                _prior_removal=removal,_fixed_prior_collinear=prior_collinear,**options)
        return jax.lax.cond(which==0,prior,accepted)

    tied=(sampler.cutoff_boundary(assets,child.parameters,child.spec,
        include_removal=spec.binding_mode=='UseNuclearModel')
        if name=='genie::SpectralFunc1d' else jnp.asarray(False))
    if selected_nuclear_fields is not None:
        tied &= ('cutoff' in selected_nuclear_fields)
        if spec.binding_mode!='UseNuclearModel':
            tied &= energy<=controls.influence_cutoff
    result=general._average(jnp.stack((mixture.stale,mixture.accepted)),
        jnp.arange(2),response,valid=valid,
        boundary=tied)
    # At zero acceptance the undefined conditional-success response is never
    # executed. At a support activation the raw boundary flag still applies.
    result=result._replace(gradient_status=jnp.where(
        (result.value_status<=Status.PHYSICAL_ZERO)&(energy==controls.influence_cutoff),
        Status.UNDEFINED_DERIVATIVE,result.gradient_status))
    return HistoryExpectation(result,mixture)


def sf1d_finite_expectation(parameters,child,*args,**kwargs):
    """Retained SF1d-specific entry point for the shared history algebra."""
    if child.selection.algorithm.name!='genie::SpectralFunc1d':
        raise ValueError('This finite-history law is specific to SpectralFunc1d')
    return spectral_finite_expectation(parameters,child,*args,**kwargs)


def sf2d_finite_expectation(parameters,child,*args,**kwargs):
    """SF2D finite history with its exact triangular proposal acceptance."""
    if child.selection.algorithm.name!='genie::SpectralFunc':
        raise ValueError('This finite-history law is specific to SpectralFunc')
    return spectral_finite_expectation(parameters,child,*args,**kwargs)
