from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from diff_xsec.core.contracts import Status
from diff_xsec.models import nuclear_smith_moniz as sm
from diff_xsec.models.nuclear_general import Target
ROOT=Path(__file__).resolve().parents[1]


def fixture():
    base=ROOT/'audit/full-port-execution-2026-10-31/nuclear-smith-moniz/pilot-v2'
    meta,*rows=[json.loads(x) for x in (base/'nominal.jsonl').read_text().splitlines()]
    parameters=json.loads((base/'nominal-comparison.json').read_text())['parameters']
    return parameters,sm.Constants(*(meta[k] for k in sm.Constants._fields)),rows


def medium(row):return sm.Medium(*(row[k] for k in ('initial_mass','final_mass','target_mass','lepton_mass','resolved_fermi_momentum','resolved_binding_energy')))


def test_native_six_flavors_and_occupation_zero():
    parameters,constants,rows=fixture()
    for row in rows:
        spec=sm.Spec(Target(row['a'],row['z'],row['probe']>0),row['probe'])
        result=sm.density(parameters,medium(row),spec,row['energy'],row['q2'],row['nu'],row['momentum'],constants=constants)
        np.testing.assert_allclose(result.total,row['value'],rtol=2e-13,atol=1e-28)
        assert result.values.shape==(1,) and np.isnan(result.errors[0])
        assert int(result.gradient_status[0])==Status.UNQUALIFIED


def test_inactive_3d_scale_and_active_ckm_derivatives():
    parameters,constants,rows=fixture();row=rows[2];spec=sm.Spec(Target(12,6,True),14)
    def fn(x):
        p=dict(parameters,**{'QEL-CC-XSecScale':x[0],'CKM-Vud':x[1]})
        return sm.density(p,medium(row),spec,8.,.5,.3,.13,constants=constants).total
    x=jnp.array([0.,parameters['CKM-Vud']]);value,grad=jax.jit(jax.value_and_grad(fn))(x)
    assert float(value)>0 and float(grad[0])==0.
    np.testing.assert_allclose(grad[1],2*value/x[1],rtol=2e-13)


def test_invalid_input_and_native_zero_are_distinct():
    parameters,constants,rows=fixture();state=medium(rows[2]);spec=sm.Spec(Target(12,6,True),14)
    for e,q,v,p,current in [(8.,.5,.3,0.,state),(8.,jnp.nan,.3,.13,state),(8.,.5,.3,.13,state._replace(fermi_momentum=jnp.inf))]:
        result=sm.density(parameters,current,spec,e,q,v,p,constants=constants)
        assert int(result.value_status[0])==Status.INVALID_INPUT and np.isnan(result.total)
    zero=sm.density(parameters,state,spec,8.,.5,.3,.4,constants=constants)
    assert float(zero.total)==0. and int(zero.value_status[0])==Status.PHYSICAL_ZERO
    tie=sm.density(parameters,state,spec,8.,.5,.3,state.fermi_momentum,constants=constants)
    assert int(tie.gradient_status[0])==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError):sm.Spec(Target(12,6,False),14)
