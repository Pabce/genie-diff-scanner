"""Current-state diffraction manifest, status and selected operator contracts."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from genie_diff_scanner.core import compile_model, compile_sum
from genie_diff_scanner.core.contracts import Current,Interaction,Target,Status
from genie_diff_scanner.core.diffractive import POINT,TOTAL,DiffractiveNumerics

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/'config/diffractive-rein-shared.json').read_text())
P=SPEC['parameters']

def interaction(probe=14,current=Current.CC):
 return Interaction(probe,current,Target(2212,1,1,'nucleon'),'DFR',2212)

def model(observable=POINT,**kwargs):
 return compile_model(SPEC,interaction=interaction(),observable=observable,**kwargs)

def test_point_statuses_and_all_operators():
 m=model();x=[[3.,.05,.5,.1],[0.,.05,.5,.1]]
 pred=m.evaluate(P,x);np.testing.assert_array_equal(pred.value_status,[[0,1]])
 jac=m.jacobian(P,x);d=np.array([.1,.2,.3]);w=np.array([.4,.6])
 np.testing.assert_allclose(m.jvp(P,x,d)[1],jac@d,rtol=2e-12,atol=1e-28)
 np.testing.assert_allclose(m.vjp(P,x,w)[1],jac.T@w,rtol=2e-12,atol=1e-28)
 np.testing.assert_allclose(jac[0,1],-.1*pred.total[0],rtol=2e-14)
 empty=replace(m,free_parameters=());assert empty.jacobian(P,x).shape==(2,0)
 assert empty.vjp(P,x,w)[1].shape==(0,)
 np.testing.assert_array_equal(empty.jvp(P,x,[])[1],[0.,0.])
 selected=model(free_parameters=('DFR-Beta',))
 recipe=compile_sum({'dfr':selected},required_components=('dfr',))
 assert recipe.free_parameters==(('dfr','DFR-Beta'),)
 params={('dfr',k):v for k,v in P.items()}
 np.testing.assert_allclose(recipe.jacobian(params,x),jac[:,1:2],rtol=2e-12,atol=1e-28)


def test_invalid_and_tie_precedence():
 m=model();x=[[3.,.05,.5,P['phase::DFR-t-max']]]
 assert m.evaluate(P,x).gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
 with pytest.raises(ValueError):m.jacobian(P,x)
 assert m.evaluate(dict(P,**{'DFR-Ma':-1.}),[[0.,.05,.5,.1]]).value_status[0,0]==Status.INVALID_INPUT
 assert m.evaluate(P,[[-1.,.05,.5,.1]]).value_status[0,0]==Status.INVALID_INPUT
 with pytest.raises(ValueError):m.jacobian(P,[[float('nan'),.05,.5,.1]])
 with pytest.raises(ValueError):replace(m,free_parameters=('unknown',)).jvp(P,[[3.,.05,.5,.1]],[1.])


def test_manifest_and_interaction_fail_closed():
 for key in ('phase_constants','assets','selectors'):
  spec=deepcopy(SPEC);spec.pop(key)
  with pytest.raises(ValueError):compile_model(spec,interaction=interaction(),observable=POINT)
 spec=deepcopy(SPEC);spec['assets']['pion_total']['sha256']='0'*64
 with pytest.raises(NotImplementedError):compile_model(spec,interaction=interaction(),observable=POINT)
 spec=deepcopy(SPEC);spec['selectors']['kinematics']='native-history'
 with pytest.raises(ValueError):compile_model(spec,interaction=interaction(),observable=POINT)
 with pytest.raises(NotImplementedError):compile_model(SPEC,interaction=replace(interaction(),target=Target(1000060120,12,6)),observable=POINT)
 with pytest.raises(NotImplementedError):model('native_total')
 with pytest.raises(TypeError):model(TOTAL,numerics='loose')


def test_total_raw_unqualified_zero_invalid_cap_and_independent_tie():
 numerical=DiffractiveNumerics(order=2,fine_order=3)
 m=model(TOTAL,numerics=numerical)
 assert m.raw_prediction(P,[[3.]]).gradient_status[0,0]==Status.UNQUALIFIED
 assert m.evaluate(P,[[0.]]).value_status[0,0]==Status.PHYSICAL_ZERO
 np.testing.assert_array_equal(m.jacobian(P,[[0.]]),[[0.,0.,0.]])
 assert m.evaluate(dict(P,**{'DFR-Ma':-1.}),[[0.]]).value_status[0,0]==Status.INVALID_INPUT
 assert m.evaluate(dict(P,**{'phase::DFR-t-max':1.}),[[3.]]).value_status[0,0]==Status.UNQUALIFIED
 with pytest.raises(ValueError):m.jacobian(P,[[3.]]) # Deliberately insufficient refinement.
 # Off-anchor valid raw values do not acquire a geometry derivative certificate.
 assert m.raw_prediction(P,[[4.]]).gradient_status[0,0]==Status.UNQUALIFIED
 spec=json.loads((ROOT/'config/diffractive-rein-independent.json').read_text())
 ind=compile_model(spec,interaction=interaction(),observable=TOTAL,numerics=numerical)
 p=dict(spec['parameters'],**{'phase::DFR-t-max':.35})
 assert ind.raw_prediction(p,[[3.]]).gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
 with pytest.raises(ValueError):ind.jacobian(p,[[3.]])


def test_schema_boolean_and_unreviewed_tau_rules_cannot_inherit_derivatives():
 spec=deepcopy(SPEC);spec['schema_version']=True
 with pytest.raises(ValueError):compile_model(spec,interaction=interaction(),observable=POINT)
 # Deliberately permissive numerical diagnostics isolate the geometry veto:
 # matching energy/cap alone must not certify a new root-node rule.
 policy=DiffractiveNumerics(order=2,fine_order=3,relative_tolerance=1e8,derivative_tolerance=1e8)
 m=compile_model(SPEC,interaction=interaction(16),observable=TOTAL,numerics=policy)
 result=m.evaluate(P,[[5.]])
 assert result.value_status[0,0] <= Status.PHYSICAL_ZERO
 assert result.gradient_status[0,0] == Status.UNQUALIFIED
 with pytest.raises(ValueError):m.jacobian(P,[[5.]])
