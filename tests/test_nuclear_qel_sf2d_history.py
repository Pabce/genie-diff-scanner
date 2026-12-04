"""Finite SF2D owner against a separately iterated state recurrence."""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_spectral as spectral,nuclear_qel_history as owner
from genie_diff_scanner.models import nuclear_qel_general as general,nuclear_sampler_history as history


@pytest.mark.parametrize('throws',[1,8,31])
def test_sf2d_history_keeps_finite_stale_mass_and_live_response_ad(monkeypatch,throws):
    grid=spectral.Grid(jnp.array([0.,.01,1.]),jnp.array([0.,.01,1.]),
        jnp.array([[1.,0.,0.],[0.,0.,0.],[0.,0.,0.]]),jnp.zeros((2,2),dtype=bool))
    probability=.0001/(6*1.1)
    np.testing.assert_allclose(history.sf2d_proposal_acceptance(grid).probability,probability,rtol=2e-15)
    child=SimpleNamespace(selection=SimpleNamespace(algorithm=SimpleNamespace(name='genie::SpectralFunc')),flags={})
    def response(parameters,*args,**options):
        value=parameters['scale']*(2. if options.get('_prior_momentum') is not None else 5.)
        return general._prediction(value,True,0)
    monkeypatch.setattr(general,'integral',response)
    def evaluate(scale,energy):
        return owner.sf2d_finite_expectation({'scale':scale},child,None,
            SimpleNamespace(binding_mode='UseGroundStateRemnant'),energy,prior_momentum=[0.,0.,.1],
            prior_removal=.02,num_throws=throws,assets=grid,prior_collinear=True)
    failure=(1-probability)**1001
    for energy,count in ((.8,throws),(12.,1)):
        state=2.;total=0.
        for _ in range(count):
            state=failure*state+(1-failure)*5.;total+=state
        expected=total/count
        result=jax.jit(lambda scale:evaluate(scale,energy))(3.)
        np.testing.assert_allclose(result.total,3*expected,rtol=2e-12)
        np.testing.assert_allclose(jax.grad(lambda scale:evaluate(scale,energy).total)(3.),expected,rtol=2e-12)
        assert result.mixture.stale>0 and result.mixture.accepted>0
