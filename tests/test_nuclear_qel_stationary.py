from dataclasses import replace
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_qel_stationary as s,nuclear_qel_com as q
from genie_diff_scanner.models import nuclear_general as n,free_weak as w,free_weak_com as free
from genie_diff_scanner.core.contracts import Prediction,Status
ROOT=Path(__file__).resolve().parents[1]


def fixture():
    rows=[json.loads(line) for line in (ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-com/points-v3/pauli-1.jsonl').read_text().splitlines()]
    meta=rows[0];parameters={key:float(value['value']) for group in ('elastic_registry','axial_registry','registry') for key,value in meta[group].items() if key in w.cc_parameter_keys()}
    row=next(row for row in rows[1:] if row['probe']==14 and row['binding_mode']=='UseNuclearModel')
    state=s.State(*(jnp.asarray(row[key]) for key in ('removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
    return parameters,state,q.Spec(n.Target(12,6,True),14)


def test_stationary_state_has_no_momentum_coordinate():
    _,state,spec=fixture()
    np.testing.assert_array_equal(state.fixed().momentum,[0.,0.,0.])
    with pytest.raises(TypeError):s.support(state.fixed(),spec,.8)


def test_full_solid_angle_and_coordinate_derivative(monkeypatch):
    def constant(*args,**kwargs):
        return Prediction(jnp.array([1.]),jnp.array([Status.OK]),jnp.array([Status.OK]),jnp.array([jnp.nan]))
    monkeypatch.setattr(q,'differential',constant)
    _,state,spec=fixture();spec=replace(spec,binding_mode='OnShell')
    # Equal physical nucleon masses keep the entire massive-lepton angular
    # range spacelike. With the native unequal masses, mass release can give
    # a small negative-Q² interval which the source correctly excludes.
    fn=jax.jit(lambda e:s.integral({},state,spec,e,order=32,coordinate='linear_q2',
                                  q2_min=0.,lepton_mass=.1,initial_mass=1.,final_mass=1.).total)
    for energy in (.5,2.,12.):
        value,derivative=jax.value_and_grad(fn)(energy)
        np.testing.assert_allclose(value,4*np.pi,rtol=2e-13)
        np.testing.assert_allclose(derivative,0.,atol=2e-11)
    native_mass_range=s.integral({},state,spec,12.,order=32,coordinate='linear_q2',q2_min=0.,lepton_mass=.1)
    assert float(native_mass_range.total)<4*np.pi


def test_stationary_on_shell_total_reduces_to_free_com():
    parameters,state,spec=fixture();spec=replace(spec,binding_mode='OnShell')
    result=s.integral(parameters,state,spec,.8,order=64)
    expected=6*free.com_total(parameters,.8,probe_pdg=14,hit_pdg=2112,order=64)
    np.testing.assert_allclose(result.total,expected,rtol=2e-11)
    assert result.values.shape==(1,) and np.isnan(result.errors[0])
    assert int(result.gradient_status[0])==Status.UNQUALIFIED


def test_support_matches_pointwise_native_contract_away_from_edges():
    parameters,state,spec=fixture()
    for removal in (-.03,.03,.12):
        current=state._replace(removal=jnp.asarray(removal));region=s.support(current,spec,.8)
        physical=q.kinematics(current.fixed(),spec,.8,0.,.71)
        transfer=jnp.linspace(physical.q2_low,physical.q2_high,65)[1:-1]
        cosine=(region.center-transfer)/region.slope
        values=jax.vmap(lambda c:q.differential(parameters,current.fixed(),spec,.8,c,.71).total)(cosine)
        expected=(transfer>region.low)&(transfer<region.high)
        np.testing.assert_array_equal(np.asarray(values)>0,np.asarray(expected))


def test_subthreshold_zero_derivative_and_malformed_input_are_distinct():
    parameters,state,spec=fixture();spec=replace(spec,probe_pdg=16)
    fn=jax.jit(lambda e:s.integral(parameters,state,spec,e,order=8).total)
    for energy in (.1,.5,2.):
        value,derivative=jax.value_and_grad(fn)(energy)
        assert float(value)==float(derivative)==0.
    for current in (state._replace(removal=jnp.nan),state._replace(pauli_kf=jnp.inf)):
        result=s.integral(parameters,current,spec,.5,order=4)
        assert int(result.value_status[0])==Status.INVALID_INPUT and np.isnan(result.total)
    result=s.integral(dict(parameters,**{'AnomMagnMoment-P':0.}),state,spec,.5,order=4)
    assert int(result.value_status[0])==Status.INVALID_INPUT and np.isnan(result.total)


def test_zero_scale_retains_unqualified_nonzero_rate_gradient():
    parameters,state,spec=fixture()
    fn=jax.jit(lambda scale:s.integral(dict(parameters,**{'QEL-CC-XSecScale':scale}),state,spec,.8,order=32))
    result=fn(0.);derivative=jax.grad(lambda scale:fn(scale).total)(0.)
    assert float(result.total)==0. and float(derivative)>0.
    assert int(result.gradient_status[0])==Status.UNQUALIFIED
