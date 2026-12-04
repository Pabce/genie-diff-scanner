import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_spp as spp


def test_all_native_isospin_weights():
    path=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak-res/spp-predicate-v2/predicate-fixtures.json'
    data=json.loads(path.read_text())
    actual=[[spp.isospin_weight(ch,r) for r in range(18)] for ch in range(1,15)]
    np.testing.assert_array_equal(actual,data['meta']['isospin_weights'])


def test_selected_resonance_bypasses_branching_and_isospin():
    values=jnp.arange(18.)+1;branch=jnp.full(18,.25)
    # N* in the charge-three-half channel would have zero isospin weight.
    assert spp.compose(values,branch,channel=1,selected_resonance=1)==2
    assert spp.compose(values,branch,channel=1,resonances=(0,),selected_resonance=1)==0
    assert spp.compose(values,branch,channel=2,resonances=())==0
    np.testing.assert_allclose(spp.compose(values,branch,channel=2,resonances=(0,0)),2*values[0]*branch[0]*2/3)


def test_composition_reverse_derivatives_and_invalid_active_child():
    values=jnp.arange(18.)+1;branch=jnp.linspace(.1,.8,18);indices=(0,1,8)
    fn=lambda br:spp.compose(values,br,channel=2,resonances=indices)
    gradient=jax.jit(jax.grad(fn))(branch)
    expected=np.zeros(18)
    for r in indices:expected[r]=values[r]*spp.isospin_weight(2,r)
    np.testing.assert_allclose(gradient,expected)
    assert jnp.isnan(fn(branch.at[1].set(jnp.nan)))
    with pytest.raises(ValueError):spp.compose(values,branch,channel=0)
