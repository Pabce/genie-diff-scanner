"""Native off-asset reset is distinct from missing bytes and stale exhaustion."""
from dataclasses import replace
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.core.nuclear_input import resolve_nuclear
from genie_diff_scanner.models import nuclear_general as nuclear,nuclear_map as mapping
from genie_diff_scanner.models import nuclear_measure as measure,nuclear_binding_domain as binding
from genie_diff_scanner.models import nuclear_qel_general as general,nuclear_qel_history as history
from test_nuclear_input import fixture as input_fixture,node
from test_nuclear_qel_local import fixture as response_fixture


def child(name,target):
    registry={'FermiMomentumTable':'Default','UseRFGMomentumCutoff':True,
        'UseRFGRemovalE':True,'RFG-MomentumCutOff':.65}
    return mapping.resolve_child(mapping.Selection(mapping.Algorithm('genie::'+name,'Default'),
        'IntegralNuclearModel'),registry,target)


@pytest.mark.parametrize('name,target',[('SpectralFunc',nuclear.Target(13,6)),
    ('SpectralFunc1d',nuclear.Target(40,18))])
def test_unprovided_target_public_zero_and_generated_atom_are_distinct(name,target):
    resolved=child(name,target)
    assert resolved.flags['native_missing_target_reset']
    np.testing.assert_array_equal(mapping.public_probability(resolved,jnp.array([.1,.4]),.02,1.3),0.)
    rule=jax.jit(lambda:measure.conditional_rule(resolved,1.3,mass=.939))()
    assert rule.valid and rule.normalization==1.
    np.testing.assert_array_equal(rule.momentum,[0.]);np.testing.assert_array_equal(rule.removal,[0.])
    np.testing.assert_array_equal(rule.weights,[1.])
    assert binding.momentum_support(resolved).upper==0.
    with pytest.raises(ValueError,match='no normalized'):
        measure.conditional_rule(resolved,1.3,mass=.939,profile='native_public_probability')


@pytest.mark.parametrize('name,target,valid_target',[('SpectralFunc',nuclear.Target(13,6),nuclear.Target(12,6)),
    ('SpectralFunc1d',nuclear.Target(40,18),nuclear.Target(13,6))])
def test_resolver_requires_assets_for_supported_targets_only(tmp_path,name,target,valid_target):
    spec=input_fixture(tmp_path)
    registry={'FermiMomentumTable':'Default'};bindings={}
    if name=='SpectralFunc1d':
        registry.update(UseRFGMomentumCutoff=True,UseRFGRemovalE=False,**{'RFG-MomentumCutOff':.65})
        bindings={'RFG-MomentumCutOff':'cutoff'}
    spec['integral']=node(name,registry,bindings)
    resolved=resolve_nuclear(spec,target=target)
    assert resolved.assets is None and resolved.child.flags['native_missing_target_reset']
    with pytest.raises(ValueError,match='assets required'):
        resolve_nuclear(spec,target=valid_target)


@pytest.mark.parametrize('name,target',[('SpectralFunc',nuclear.Target(13,6)),
    ('SpectralFunc1d',nuclear.Target(40,18))])
def test_raw_and_finite_owners_observe_fresh_zero_state_even_with_prior(monkeypatch,name,target):
    target=nuclear.Target(target.a,target.z,True)
    parameters,medium,spec=response_fixture();spec=replace(spec,target=target)
    resolved=child(name,target)
    def response(parameters,state,spec,energy,**kwargs):
        assert kwargs['fixed_collinear'] is True
        value=jnp.where(jnp.all(state.momentum==0.)&(state.removal==0.),parameters['QEL-CC-XSecScale'],jnp.nan)
        return general._prediction(value,jnp.isfinite(value),Status.OK)
    monkeypatch.setattr(general.invariants,'integral',response)
    config=general.NativeConfig(pauli_local=True,vertex_method='uniform_volume')
    direct=general.fixed_radius(parameters,resolved,medium,spec,.8,1.3,config=config,
        _prior_momentum=jnp.array([.2,.3,.4]),_prior_removal=.1)
    assert direct.value_status[0]==Status.OK and direct.total==parameters['QEL-CC-XSecScale']
    for energy in (.8,12.):
        result=history.spectral_finite_expectation(parameters,resolved,medium,spec,energy,
            prior_momentum=[.2,.3,.4],prior_removal=.1,num_throws=8,assets=None,
            config=config,rule=general.Rule(2,2,2,2,2,2))
        np.testing.assert_allclose(result.total,parameters['QEL-CC-XSecScale'],rtol=2e-14)
        np.testing.assert_array_equal(result.mixture[:3],[0.,0.,1.])
