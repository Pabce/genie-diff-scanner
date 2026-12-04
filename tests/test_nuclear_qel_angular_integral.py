from dataclasses import replace
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_qel_angular_integral as ai,nuclear_qel_angles as a,nuclear_qel_com as q,nuclear_general as n,free_weak as w,free_weak_com as free
from genie_diff_scanner.core.contracts import Status
ROOT=Path(__file__).resolve().parents[1]
def fixture():
 rows=[json.loads(l) for l in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/points-v3/pauli-1.jsonl').read_text().splitlines()];meta=rows[0];p={k:float(v['value']) for name in ('elastic_registry','axial_registry','registry') for k,v in meta[name].items() if k in w.cc_parameter_keys()};r=next(r for r in rows[1:] if r['probe']==14 and r['binding_mode']=='UseNuclearModel' and r['momentum'][0]>.1)
 state=q.State(*(jnp.asarray(r[k]) for k in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));return p,state,q.Spec(n.Target(12,6,True),14)


def test_checked_zero_scale_does_not_promote_nonzero_derivative():
 p,state,spec=fixture();p=dict(p);p['QEL-CC-XSecScale']=0.
 got=ai.checked_integral(p,state,spec,.8,order=6,phi_order=6)
 assert int(got.value_status[0])==Status.PHYSICAL_ZERO
 assert int(got.gradient_status[0])==Status.UNQUALIFIED
 derivative=jax.grad(lambda scale:ai.integral(dict(p,**{'QEL-CC-XSecScale':scale}),state,spec,.8,order=6,phi_order=6).total)(0.)
 assert jnp.isfinite(derivative) and derivative>0
 degenerate=state._replace(momentum=jnp.zeros(3))
 got=ai.checked_integral(p,degenerate,spec,.8,order=6,phi_order=6)
 assert int(got.gradient_status[0])==Status.UNDEFINED_DERIVATIVE

def test_quadratic_linear_limit_has_implicit_coefficient_derivative():
 coefficients=jnp.array([0.,2.,-3.]);roots,tangent=jax.jvp(ai._polynomial_roots,(coefficients,),(jnp.array([1.,0.,0.]),))
 np.testing.assert_array_equal(roots,[1.5,1.5]);np.testing.assert_allclose(tangent,[-1.125,-1.125],atol=0.)
 np.testing.assert_allclose(jnp.sort(ai._polynomial_roots(jnp.array([1.,-3.,2.]))),[1.,2.],atol=1e-15)

def test_unvetoed_measure_and_stationary_native_free_total():
 p,state,spec=fixture();state=state._replace(momentum=jnp.zeros(3));spec=replace(spec,binding_mode='OnShell');frame=a.frame(state,spec,.8);rule=ai.rule(state,spec,.8,order=32,phi_order=16)
 np.testing.assert_allclose(jnp.sum(rule.weights),2*jnp.pi*(frame.q2_high-frame.q2_low),rtol=3e-13)
 result=ai.integral(p,state,spec,.8,order=32,phi_order=16);expected=6*free.com_total(p,.8,probe_pdg=14,hit_pdg=2112,order=64)
 assert float(result.total)==pytest.approx(float(expected),rel=2e-11);assert np.isnan(result.errors[0]);assert int(result.gradient_status[0])==Status.UNDEFINED_DERIVATIVE

def test_moving_removal_derivative_and_rule_refinement():
 p,state,spec=fixture();fn=jax.jit(lambda removal:ai.integral(p,state._replace(removal=removal),spec,.8,order=24,phi_order=24).total);h=1e-6
 derivative=float(jax.grad(fn)(state.removal));fd=(float(fn(state.removal+h))-float(fn(state.removal-h)))/(2*h)
 assert derivative==pytest.approx(fd,rel=2e-6)
 checked=ai.checked_integral(p,state,spec,.8,order=12,phi_order=12,rtol=1e-5)
 assert int(checked.value_status[0])==Status.OK;assert int(checked.gradient_status[0])==Status.UNQUALIFIED;assert np.isfinite(checked.errors[0])
 failed=ai.checked_integral(p,state,spec,.8,order=4,phi_order=4,rtol=1e-12)
 assert int(failed.value_status[0])==Status.NONCONVERGED;assert np.isnan(failed.total)

def test_subthreshold_and_invalid_inputs_are_distinct():
 p,state,spec=fixture();spec=replace(spec,probe_pdg=16)
 fn=jax.jit(lambda energy:ai.integral(p,state,spec,energy,order=8,phi_order=8).total)
 for energy in (.1,.5,2.):assert float(fn(energy))==0.;assert float(jax.grad(fn)(energy))==0.
 bad=ai.integral(p,state._replace(removal=jnp.nan),spec,5.,order=4,phi_order=4);assert int(bad.value_status[0])==Status.INVALID_INPUT;assert np.isnan(bad.total)
