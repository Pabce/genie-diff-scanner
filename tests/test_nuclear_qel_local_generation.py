"""Generation support is checked before binding and the above-cutoff p reset."""
from types import SimpleNamespace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_general as nuclear,nuclear_map as mapping
from genie_diff_scanner.models import nuclear_measure as measure,nuclear_qel_general as general
from genie_diff_scanner.models import nuclear_qel_local as local,nuclear_qel_com as com


def child(pmax,cutoff,*,force_positive=False,use_mb=True):
    return mapping.resolve_child(mapping.Selection(mapping.Algorithm('genie::LocalFGM','Default'),
        'IntegralNuclearModel'),{'FermiMomentumTable':'Default','LFG-MomentumMax':pmax,
        'LFG-MomentumCutOff':cutoff,'SRC-Fraction':.2,'LFG-MomentumDependentErmv':True,
        'LFG-ForcePositiveErmv':force_positive,'LFG-UseMBDistForNegativeErmv':use_mb,
        'SRC-Ermv-C':.12,'SRC-Ermv-sigma':.1,'RFG-NucRemovalE@Pdg=1000060120':.02},
        nuclear.Target(12,6,True))


@pytest.mark.parametrize('energy',[.8,12.])
def test_nonreal_replacement_is_not_hidden_by_healthy_nodes_or_momentum_reset(monkeypatch,energy):
    medium=local.Medium(11.1748631,10.2540193,11.1916902,.1973269804,.1973269804)
    spec=com.Spec(nuclear.Target(12,6,True),14,'OnShell')
    harmless=measure.StateRule(jnp.array([.01]),jnp.array([.02]),jnp.array([1.]),jnp.asarray(1.),jnp.asarray(True))
    monkeypatch.setattr(general.measure,'conditional_rule',lambda *a,**k:harmless)
    monkeypatch.setattr(general.radial,'radial_partition',lambda *a,**k:jnp.array([0.,4.]))
    monkeypatch.setattr(general.measure,'vertex_rule',lambda *a,**k:SimpleNamespace(
        radius=jnp.array([1.3]),weights=jnp.array([1.]),valid=jnp.asarray(True),derivative_boundary=jnp.asarray(False)))
    monkeypatch.setattr(general,'fold_states',lambda *a,**k:general._prediction(jnp.asarray(1.),True,Status.OK))
    rule=general.Rule(2,2,2,2,2)
    for parameters,expected in ((child(6.0005,5.99037),Status.INVALID_INPUT),
                                (child(1.0005,.99037),Status.OK)):
        prediction=jax.jit(lambda:general.integral({},parameters,medium,spec,energy,rule=rule))()
        assert int(prediction.value_status[0])==expected
        fixed=jax.jit(lambda:general.fixed_radius({},parameters,medium,spec,energy,1.3,
            rule=rule,zero_momentum=energy>10.))()
        assert int(fixed.value_status[0])==expected


@pytest.mark.parametrize('energy',[.8,12.])
@pytest.mark.parametrize('force_positive',[False,True])
@pytest.mark.parametrize('use_mb',[False,True])
def test_ground_binding_uses_full_accepted_support_before_quadrature(monkeypatch,energy,force_positive,use_mb):
    medium=local.Medium(11.1748631,10.2540193,11.1916902,.1973269804,.1973269804)
    spec=com.Spec(nuclear.Target(12,6,True),14,'UseGroundStateRemnant')
    parameters=child(1.0005,.99037,force_positive=force_positive,use_mb=use_mb)
    harmless=measure.StateRule(jnp.array([.01]),jnp.array([.02]),jnp.array([1.]),jnp.asarray(1.),jnp.asarray(True))
    monkeypatch.setattr(general.measure,'conditional_rule',lambda *a,**k:harmless)
    monkeypatch.setattr(general.radial,'radial_partition',lambda *a,**k:jnp.array([0.,4.]))
    monkeypatch.setattr(general.measure,'vertex_rule',lambda *a,**k:SimpleNamespace(
        radius=jnp.array([1.3]),weights=jnp.array([1.]),valid=jnp.asarray(True),derivative_boundary=jnp.asarray(False)))
    monkeypatch.setattr(general,'fold_states',lambda *a,**k:general._prediction(jnp.asarray(1.),True,Status.OK))
    expected=Status.OK if force_positive or energy>10. else Status.INVALID_INPUT
    rule=general.Rule(2,2,2,2,2)
    value=jax.jit(lambda:general.integral({},parameters,medium,spec,energy,rule=rule))()
    assert int(value.value_status[0])==expected
    fixed=jax.jit(lambda:general.fixed_radius({},parameters,medium,spec,energy,1.3,
        rule=rule,zero_momentum=energy>10.))()
    assert int(fixed.value_status[0])==expected


@pytest.mark.parametrize('energy',[.8,12.])
@pytest.mark.parametrize('force_positive',[False,True])
def test_valencia_binding_checks_support_before_nodes_and_respects_reset(monkeypatch,energy,force_positive):
    medium=local.Medium(11.1748631,10.2540193,11.1916902,.1973269804,.1973269804)
    spec=com.Spec(nuclear.Target(12,6,True),14,'ValenciaStyleQValue')
    parameters=child(6.0005,5.99037,force_positive=force_positive,use_mb=False)
    harmless=measure.StateRule(jnp.array([.01]),jnp.array([.02]),jnp.array([1.]),jnp.asarray(1.),jnp.asarray(True))
    monkeypatch.setattr(general.measure,'conditional_rule',lambda *a,**k:harmless)
    monkeypatch.setattr(general.radial,'radial_partition',lambda *a,**k:jnp.array([0.,4.]))
    monkeypatch.setattr(general.measure,'vertex_rule',lambda *a,**k:SimpleNamespace(
        radius=jnp.array([1.3]),weights=jnp.array([1.]),valid=jnp.asarray(True),derivative_boundary=jnp.asarray(False)))
    monkeypatch.setattr(general,'fold_states',lambda *a,**k:general._prediction(jnp.asarray(1.),True,Status.OK))
    expected=Status.OK if force_positive or energy>10. else Status.INVALID_INPUT
    rule=general.Rule(2,2,2,2,2)
    value=jax.jit(lambda:general.integral({},parameters,medium,spec,energy,rule=rule))()
    assert int(value.value_status[0])==expected
    fixed=jax.jit(lambda:general.fixed_radius({},parameters,medium,spec,energy,1.3,
        rule=rule,zero_momentum=energy>10.))()
    assert int(fixed.value_status[0])==expected


def test_valencia_unresolved_certificate_is_unsupported(monkeypatch):
    medium=local.Medium(11.1748631,10.2540193,11.1916902,.1973269804,.1973269804)
    spec=com.Spec(nuclear.Target(12,6,True),14,'ValenciaStyleQValue')
    parameters=child(1.0005,.99037,force_positive=True,use_mb=False)
    domain=general.binding_domain.BindingDomain(jnp.asarray(False),jnp.asarray(False),
        jnp.asarray(False),jnp.asarray(.3),jnp.asarray(jnp.nan))
    monkeypatch.setattr(general.binding_domain,'local_valencia_binding_domain',lambda *a,**k:domain)
    monkeypatch.setattr(general.binding_domain,'local_valencia_fixed_binding_domain',lambda *a,**k:domain)
    monkeypatch.setattr(general,'fold_states',lambda *a,**k:general._prediction(jnp.asarray(1.),True,Status.OK))
    monkeypatch.setattr(general.radial,'radial_partition',lambda *a,**k:jnp.array([0.,4.]))
    monkeypatch.setattr(general.measure,'vertex_rule',lambda *a,**k:SimpleNamespace(
        radius=jnp.array([1.3]),weights=jnp.array([1.]),valid=jnp.asarray(True),derivative_boundary=jnp.asarray(False)))
    harmless=measure.StateRule(jnp.array([.01]),jnp.array([.02]),jnp.array([1.]),jnp.asarray(1.),jnp.asarray(True))
    monkeypatch.setattr(general.measure,'conditional_rule',lambda *a,**k:harmless)
    rule=general.Rule(2,2,2,2,2)
    for prediction in (general.integral({},parameters,medium,spec,.8,rule=rule),
                       general.fixed_radius({},parameters,medium,spec,.8,1.3,rule=rule)):
        assert int(prediction.value_status[0])==Status.UNSUPPORTED
        assert int(prediction.gradient_status[0])==Status.UNSUPPORTED
