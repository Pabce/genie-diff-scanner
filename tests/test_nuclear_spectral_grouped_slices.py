"""Checkpoint slices preserve every weight of a partitioned SF2D marginal."""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_general as nuclear,nuclear_map as mapping
from genie_diff_scanner.models import nuclear_measure as measure,nuclear_qel_general as general
from genie_diff_scanner.models import nuclear_qel_local as local,nuclear_qel_com as com


@pytest.mark.parametrize('model,partition,pieces',[
    ('SpectralFunc','response',2),('EffectiveSF','global',3),('EffectiveSF','response',3)])
def test_spectral_cdf_slices_are_not_individually_renormalized(monkeypatch,model,partition,pieces):
    target=nuclear.Target(12,6,True)
    registry={'FermiMomentumTable':'Default'}
    if model=='EffectiveSF':
        registry['UseElFFTransverseEnhancement']=False
        registry.update({k+'@Pdg=1000060120':v for k,v in
            dict(bs=2.12,bp=.7366,alpha=12.94,beta=10.62,c1=197.,c2=9.94,c3=4.36e-5).items()})
    child=mapping.resolve_child(mapping.Selection(mapping.Algorithm('genie::'+model,'Default'),
        'IntegralNuclearModel'),registry,target)
    medium=local.Medium(11.1748631,10.2540193,11.1916902,.1973269804,.1973269804)
    spec=com.Spec(target,14,'UseGroundStateRemnant',do_pauli=False)
    weights=jnp.arange(1.,pieces*4+1)
    states=measure.StateRule(weights*.02,jnp.zeros(pieces*4),weights/jnp.sum(weights),
        jnp.asarray(1.),jnp.asarray(True))
    monkeypatch.setattr(general.invariants,'integral',
        lambda parameters,state,*args,**kwargs:general._prediction(
            jnp.dot(state.momentum,state.momentum),True,Status.OK))
    monkeypatch.setattr(general.com,'differential',
        lambda *args,**kwargs:general._prediction(jnp.asarray(1.),True,Status.OK))
    monkeypatch.setattr(general.local,'orientation_rule_for_state',lambda *args,**kwargs:
        SimpleNamespace(cosine=jnp.array([-.5,.5]),weights=jnp.array([.5,.5]),
            valid=jnp.asarray(True),degenerate=jnp.asarray(False)))
    options=dict(config=general.NativeConfig(momentum_partition=partition,vertex_quadrature='pauli_cdf',
        effective_quadrature='positive_components' if model=='EffectiveSF' else 'combined'),
        rule=general.Rule(2,4,2,2,2))
    def evaluate(part):
        return general.fold_states({},child,states,medium,spec,.8,0.,_state_slice=part,**options).total
    complete=jax.jit(lambda:evaluate(None))()
    pieces=[jax.jit(lambda part=part:evaluate(part))() for part in ((0,2),(2,4))]
    np.testing.assert_allclose(sum(pieces),complete,rtol=3e-14)
    np.testing.assert_allclose(complete,jnp.dot(states.weights,states.momentum**2),rtol=3e-14)
    assert float(pieces[0])<float(complete) and float(pieces[1])<float(complete)
