from dataclasses import replace
import copy
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from genie_diff_scanner.core import Current,Interaction,Target,Status,compile_model
from genie_diff_scanner.core.bardin import POINT,BIN,RANGE,BardinNumerics
from genie_diff_scanner.core.composition import compile_sum
ROOT=Path(__file__).resolve().parents[1]

def model(obs=POINT,label='native_qk31',target=1000010010,**kw):
 s=json.loads((ROOT/f'config/compiled-bardin-{label}.json').read_text())
 i=Interaction(14,Current.CC,Target(target,target//10%1000,target//10000%1000),'IMD')
 return compile_model(s,interaction=i,observable=obs,**kw),s

def interior(s):
 return next([r[1],r[2]] for r in s['anchors'][POINT] if r[0]==1000010010 and r[1]==20. and .05<r[2]<.3)

def test_empty_xml_operators_check_values_and_shapes():
 m,s=model();x=[interior(s)];assert m.parameter_names==m.free_parameters==m.parameter_registry==()
 assert m.evaluate({},x).value_status[0,0]==Status.OK
 assert m.raw_prediction({},x).gradient_status[0,0]==Status.UNQUALIFIED
 assert m.jacobian({},x).shape==(1,0)
 np.testing.assert_array_equal(m.jvp({},x,[])[1],[0.])
 assert m.vjp({},x,[1.])[1].shape==(0,)
 for p in ({'alpha':.1},{'electron_mass':.0005}):
  with pytest.raises(ValueError):m.evaluate(p,x)
 with pytest.raises(ValueError):m.jvp({},x,[1.])
 with pytest.raises(ValueError):m.vjp({},x,[np.nan])
 with pytest.raises(ValueError):m.vjp({},x,[])
 with pytest.raises(ValueError):replace(m,free_parameters=('invented',)).jacobian({},x)
 with pytest.raises(ValueError):model(free_parameters=['alpha'])

def test_converged_density_is_distinct_and_unqualified():
 native,s=model();x=[interior(s)];conv,_=model(label='converged')
 assert np.isfinite(conv.evaluate({},x).values[0,0])
 assert conv.evaluate({},x).value_status[0,0]==Status.UNQUALIFIED
 assert np.isnan(conv.evaluate({},x).total[0])
 with pytest.raises(ValueError):conv.jacobian({},x)
 assert np.isnan(native.evaluate({},x).errors[0,0])

@pytest.mark.parametrize('obs',[BIN,RANGE])
def test_ordinary_integrals_and_checked_empty_composition(obs):
 m,s=model(obs);x=[[20.,.05,.2]] if obs==BIN else [[20.]]
 p=m.evaluate({},x);assert p.value_status[0,0]==Status.OK and np.isfinite(p.errors[0,0])
 assert m.jacobian({},x).shape==(1,0)
 total=compile_sum({'imd':m},required_components=('imd',),parameter_bindings={'imd':{}},free_parameters=())
 np.testing.assert_array_equal(total.evaluate({},x).total,p.total)
 assert total.jacobian({},x).shape==(1,0) and total.vjp({},x,[1.])[1].shape==(0,)
 bad=[[21.,.05,.2]] if obs==BIN else [[21.]]
 assert np.isnan(total.evaluate({},bad).total[0])
 with pytest.raises(ValueError):total.jacobian({},bad)
 with pytest.raises(ValueError):total.vjp({},bad,[1.])
 tight,_=model(obs,numerics=BardinNumerics(relative_tolerance=1e-20))
 assert tight.evaluate({},x).value_status[0,0]==Status.NONCONVERGED
 with pytest.raises(ValueError):tight.jacobian({},x)

def test_invalid_zero_and_signed_density_contract():
 m,s=model();assert m.evaluate({},[[5.,.1]]).value_status[0,0]==Status.PHYSICAL_ZERO
 for x in ([[0.,.1]],[[-1.,.1]],[[20.,np.nan]],[[np.inf,.1]]):
  assert m.evaluate({},x).value_status[0,0]==Status.INVALID_INPUT
  with pytest.raises(ValueError):m.jacobian({},x)
 b,_=model(BIN)
 assert b.evaluate({},[[20.,.2,.2]]).value_status[0,0]==Status.PHYSICAL_ZERO
 assert b.evaluate({},[[20.,.3,.2]]).value_status[0,0]==Status.INVALID_INPUT
 for energy in [0.,-1.,np.nan,np.inf]:
  assert b.evaluate({},[[energy,.2,.2]]).value_status[0,0]==Status.INVALID_INPUT
 # A valid unretained positive point remains numerically visible but unavailable.
 x=[[20.,.23456789]];assert m.evaluate({},x).value_status[0,0]==Status.UNQUALIFIED
 with pytest.raises(ValueError):m.jacobian({},x)

def test_target_scaling_and_explicit_literal_total_rejection():
 h,s=model();x=[interior(s)];c,_=model(target=1000060120);f,_=model(label='native_qk31-free-electron',target=1000060120)
 np.testing.assert_allclose(c.evaluate({},x).total,6*h.evaluate({},x).total,rtol=2e-15)
 np.testing.assert_array_equal(f.evaluate({},x).total,h.evaluate({},x).total)
 assert f.measure.normalization=='per_electron' and c.measure.normalization=='per_nucleus'
 with pytest.raises(NotImplementedError):model('native_IMDXSec_total')
 with pytest.raises(NotImplementedError):model(BIN,target=1000060120)
 with pytest.raises(NotImplementedError):model(label='native_qk31-free-electron')

def test_manifest_identity_immutability_and_structure():
 from genie_diff_scanner.core.contracts import load_model_manifest
 from genie_diff_scanner.core.bardin import digest
 m,s=model();x=[interior(s)];before=np.array(m.evaluate({},x).total)
 frozen=load_model_manifest(ROOT/'config/compiled-bardin-native_qk31.json');assert digest(s)==digest(frozen)
 compiled=compile_model(frozen,interaction=m.interaction,observable=POINT)
 np.testing.assert_array_equal(compiled.evaluate({},x).total,before)
 for key,value in [('constants',{'alpha':1.}),('assets',{'anything':'x'}),('parameters',{'mass':1.})]:
  bad=copy.deepcopy(s);bad[key]=value
  with pytest.raises(ValueError):compile_model(bad,interaction=m.interaction,observable=POINT)
 s['anchors'][POINT].clear();s['constants']['alpha']=1.;s['selectors']['li2_profile']='converged'
 np.testing.assert_array_equal(m.evaluate({},x).total,before)
 for n in [dict(fine_order=64),dict(li2_order=64),dict(relative_tolerance=1e-4)]:
  with pytest.raises(ValueError):BardinNumerics(**n)


def test_finite_arithmetic_failure_is_not_malformed_input():
 m,_=model()
 p=m.evaluate({},[[1e308,.1]])
 assert not np.isfinite(p.values[0,0])
 assert p.value_status[0,0]==Status.NONCONVERGED
 with pytest.raises(ValueError):m.jacobian({},[[1e308,.1]])
