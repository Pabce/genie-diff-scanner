from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import nuclear_smith_moniz as sm
from genie_diff_scanner.models.nuclear_general import Target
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


def test_stationary_contact_matches_adjacent_native_zero():
    parameters,constants,_=fixture()
    medium=sm.Medium(.939565413,.938272081,11.1748631,.0005109989461,.221,.02)
    state=sm.Spec(Target(12,6,True),12)
    q2=.13076782514178986
    points=jnp.array([np.nextafter(q2,0.),q2])
    result=jax.jit(lambda q:sm.density(parameters,medium,state,.8,q,.09,0.,constants=constants))(points)
    np.testing.assert_array_equal(result.value_status[0],[Status.PHYSICAL_ZERO,Status.UNQUALIFIED])
    assert result.total[0]==0. and np.isnan(result.total[1])


def test_invalid_input_and_native_zero_are_distinct():
    parameters,constants,rows=fixture();state=medium(rows[2]);spec=sm.Spec(Target(12,6,True),14)
    for e,q,v,p,current in [(8.,.5,.3,-.1,state),(8.,jnp.nan,.3,.13,state),(8.,.5,.3,.13,state._replace(fermi_momentum=jnp.inf))]:
        result=sm.density(parameters,current,spec,e,q,v,p,constants=constants)
        assert int(result.value_status[0])==Status.INVALID_INPUT and np.isnan(result.total)
    zero=sm.density(parameters,state,spec,8.,.5,.3,.4,constants=constants)
    assert float(zero.total)==0. and int(zero.value_status[0])==Status.PHYSICAL_ZERO
    tie=sm.density(parameters,state,spec,8.,.5,.3,state.fermi_momentum,constants=constants)
    assert int(tie.gradient_status[0])==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError):sm.Spec(Target(12,6,False),14)


def test_native_occupation_primal_and_analytic_overflow_tangents():
    # Native subtraction order is retained even where exp overflows or the
    # subtraction rounds to zero. Decimal gives an independent derivative.
    import decimal
    values=np.array([-1000.,-710.,-100.,-2.,0.,2.,100.,700.,710.,1000.])
    native=lambda x:1-1/(1+jnp.exp(x))
    np.testing.assert_array_equal(jax.jit(sm._fermi_empty)(values),jax.jit(native)(values))
    with decimal.localcontext() as ctx:
        ctx.prec=70
        expected=np.array([float((x:=decimal.Decimal(str(v)).exp())/(1+x)**2) for v in values])
    forward=np.asarray(jax.jit(lambda x:jax.jvp(sm._fermi_empty,(x,),(jnp.ones_like(x),))[1])(values))
    reverse=np.asarray(jax.jit(jax.grad(lambda x:jnp.sum(sm._fermi_empty(x))))(values))
    assert np.isfinite(forward).all() and np.isfinite(reverse).all()
    np.testing.assert_allclose(forward,expected,rtol=3e-14,atol=1e-307)
    np.testing.assert_array_equal(forward,reverse)
