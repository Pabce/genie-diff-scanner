"""LS laboratory chart against independent linked COM-integral receipts."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_qel_com as com,nuclear_general as nuclear,free_weak as weak
from genie_diff_scanner.models import nuclear_qel_transfer_integral as transfer
from genie_diff_scanner.core.contracts import Status
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear'


def fixture():
    with (BASE/'ls-transfer-pilot-v2/ground-32-native.jsonl').open() as stream:
        meta=json.loads(next(stream))
    parameters={k:jnp.asarray(v['value']) for group in ('registry','elastic_registry','axial_registry')
        for k,v in meta[group].items() if k in weak.cc_parameter_keys()}
    state=com.State(jnp.array((0.,0.,.43)),0.,11.1748631,10.2540193,11.1916902,.221,.221,0.)
    return parameters,state


@pytest.mark.parametrize('mode,p,expected',[
    ('UseGroundStateRemnant',.43,7.663159166239664e-11),
    ('ValenciaStyleQValue',.19,1.3736784543190316e-10),
    ('OnShell',.12,1.5203015742774256e-10)])
def test_isotropic_chart_matches_independent_linked_point_sums(mode,p,expected):
    parameters,state=fixture();state=state._replace(momentum=jnp.array((0.,0.,p)))
    spec=com.Spec(nuclear.Target(12,6,True),14,mode,False)
    result=jax.jit(lambda:transfer.integral(parameters,state,spec,.8))()
    np.testing.assert_allclose(result.total,expected,rtol=2e-12)
    assert int(result.value_status[0])==Status.OK
    assert int(result.gradient_status[0])==Status.UNQUALIFIED


def test_closed_phase_space_keeps_zero_and_zero_energy_derivative():
    parameters,state=fixture();spec=com.Spec(nuclear.Target(12,6,True),16,'UseGroundStateRemnant',False)
    fn=jax.jit(lambda energy:transfer.integral(parameters,state,spec,energy,order=8,transfer_order=8).total)
    assert float(fn(.1))==0.
    assert float(jax.grad(fn)(.1))==0.


def test_invalid_scale_is_not_a_physical_zero():
    parameters,state=fixture();parameters['QEL-CC-XSecScale']=jnp.asarray(-1.)
    spec=com.Spec(nuclear.Target(12,6,True),14,'UseGroundStateRemnant',False)
    result=jax.jit(lambda:transfer.integral(parameters,state,spec,.8,order=8,transfer_order=8))()
    assert int(result.value_status[0])==Status.INVALID_INPUT
    assert np.isnan(result.total)


def test_closed_interval_skips_undefined_form_factor_cotangents():
    parameters,state=fixture();spec=com.Spec(nuclear.Target(12,6,True),16,'UseGroundStateRemnant',False)
    # A closed physical interval must not evaluate this deliberately undefined
    # callback, including its derivative. This catches post-hoc zero masking.
    def unavailable(tree,q2,**kwargs):
        return jnp.full((4,),jnp.sqrt(-tree['QEL-CC-XSecScale']))
    def fn(scale):
        p={**parameters,'QEL-CC-XSecScale':scale}
        return transfer.integral(p,state,spec,.1,order=8,transfer_order=8,form_factors=unavailable).total
    assert float(jax.jit(fn)(1.))==0.
    assert float(jax.jit(jax.grad(fn))(1.))==0.


def test_manifest_refines_the_stationary_fallback_as_well():
    from genie_diff_scanner.core.compiled import compile_model
    from genie_diff_scanner.core.contracts import Current,Interaction,Target
    manifest=json.loads((BASE/'general-transfer-snapshot-v1/valencia-manifest.json').read_text())
    manifest['fine_rule']['angular']=manifest['coarse_rule']['angular']
    with pytest.raises(ValueError,match='stationary angular branch'):
        compile_model(manifest,interaction=Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112),
            observable='new_qel_nuclear_expectation',asset_root=ROOT,free_parameters=['axial::QEL-Ma'])
