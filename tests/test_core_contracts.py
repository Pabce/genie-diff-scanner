import json
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import (
    Asset, Capability, Current, Interaction, Measure, Parameter, Qualification,
    Status, Target, complete_total, load_model_manifest, validate_parameter_selection,
)
from genie_diff_scanner.core.adapters import c12_prediction, nuclear_histogram_prediction, free_elastic_q2_prediction
from genie_diff_scanner.observables.c12 import Result


def test_totals_fail_closed_in_jit_and_do_not_hide_missing_components():
    total = jax.jit(complete_total)
    assert total(jnp.array([1., 0.]), jnp.array([Status.OK, Status.PHYSICAL_ZERO])) == 1.
    assert np.isnan(total(jnp.array([1., 0.]), jnp.array([Status.OK, Status.UNSUPPORTED])))
    assert np.isnan(total(jnp.array([1., 2.]), jnp.array([Status.OK, Status.PHYSICAL_ZERO])))
    assert np.isnan(total(jnp.array([1., jnp.nan]), jnp.array([Status.OK, Status.OK])))
    assert np.isnan(total(jnp.array([1., 2.]), jnp.array([Status.OK, Status.UNSUPPORTED]),
                          jnp.array([1, 1])))
    assert total(jnp.array([1., 2.]), jnp.array([Status.OK, Status.UNSUPPORTED]),
                  jnp.array([1, 0])) == 1.
    with pytest.raises(ValueError):
        complete_total(jnp.array([]), jnp.array([]))


def test_c12_adapter_preserves_value_versus_derivative_acceptance():
    old = Result(jnp.array([2., 3., 4., 5.]), jnp.array([0, 1, 0, 0]), jnp.zeros(4))
    new = c12_prediction(old)
    assert new.total == old.total == 14.
    assert new.gradient_status[1] == Status.UNDEFINED_DERIVATIVE
    bad = old._replace(statuses=old.statuses.at[3].set(3))
    assert np.isnan(c12_prediction(bad).total)


def test_consumer_scopes_and_unsupported_parameters_cannot_alias_or_zero():
    a = Parameter('a/Default', 'CommonParam', 'Mv', activity='active')
    b = Parameter('b/Default', 'CommonParam', 'Mv', activity='unsupported')
    assert validate_parameter_selection([a, b], [a.identity]) == (a,)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        validate_parameter_selection([a, b], [b.identity])
    with pytest.raises(ValueError, match='Unknown'):
        validate_parameter_selection([a], [('a/Default', 'other', 'Mv', None)])


def test_delta_and_total_only_measures_cannot_be_fabricated_densities():
    with pytest.raises(ValueError, match='analytic support'):
        Measure(('Eprime', 'costheta'), 'nb', 'per_nucleon', kind='delta')
    with pytest.raises(ValueError, match='no differential'):
        Measure(('Q2',), 'nb', 'per_nucleon', kind='total')
    Measure((), 'nb', 'per_electron', kind='total')


def test_target_and_evidence_validation():
    target = Target(1000060120, 12, 6)
    with pytest.raises(ValueError):
        Target(1000060120, 40, 18)
    interaction = Interaction(11, Current.EM, target, 'QE')
    with pytest.raises(ValueError, match='evidence'):
        Capability('x', 'Default', interaction,
                   Measure(('Q2',), 'nb/GeV2', 'per_nucleus'), 'ref', value=Qualification.QUALIFIED)


def test_asset_construction_dependencies_and_immutable_manifest(tmp_path):
    asset = tmp_path/'asset';asset.write_bytes(b'table')
    import hashlib
    a = Asset(str(asset), hashlib.sha256(b'table').hexdigest(), ('evolution_scale',))
    a.verify()
    with pytest.raises(ValueError, match='live builder'):
        a.verify(['evolution_scale'])
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(schema_version=1, algorithm='a', configuration='d',
                                       reference_profile='p', parameters=[{'key': 'x'}], assets=[])))
    loaded = load_model_manifest(manifest)
    with pytest.raises(TypeError):
        loaded['parameters'][0]['key'] = 'y'


def test_free_and_conditional_nuclear_vertical_adapters():
    from genie_diff_scanner.models import nuclear_general as n
    histogram = n.local_histogram(n.LocalParameters(src_fraction=.2), .221, n.HistogramSpec(1000))
    result = nuclear_histogram_prediction(histogram)
    np.testing.assert_allclose(result.total.sum(), 1., atol=1e-14)
    assert np.all(result.gradient_status == Status.UNQUALIFIED)
    free = free_elastic_q2_prediction(1., .2, .938, jnp.array([1., 2.79, 0., -1.91]),
                                     proton=True, alpha=1/137.036)
    assert free.total[0] > 0 and free.values.shape == (1, 1)
    zero = free_elastic_q2_prediction(1., .01, .938, jnp.array([1., 2.79, 0., -1.91]),
                                     proton=True, alpha=1/137.036)
    assert zero.total[0] == 0 and zero.value_status[0, 0] == Status.PHYSICAL_ZERO
