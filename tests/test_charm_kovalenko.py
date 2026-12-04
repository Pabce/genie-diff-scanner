import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bounded_qag31 as rule,charm_kovalenko as model
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.core import Target,Current,Status

ROOT=Path(__file__).resolve().parents[1]
F=json.loads((ROOT/'audit/full-port-execution-2026-10-31/charm-slow/standalone-v1/inputs.json').read_text())['cases'][0]
GRID=prepare(load(F['asset_path']))
P={'charm':{'Scale-LambdaP':.8*.0102,'Scale-SigmaP':.8*.0028,'Scale-SigmaPP':.8*.0159,
            'Res-DeltaM-Lambda':.56,'Res-DeltaM-Sigma':.2,'Mo':np.sqrt(.1)},'pdf':{}}
OPTS=dict(target=Target(1000060120,12,6),hit_pdg=2112,probe_pdg=14,current=Current.CC,
          charm_pdg=4122,hit_mass=.939565413,resonance_mass=2.28646,
          lepton_mass=.1056583745,gf=1.16639e-5)


def test_embedded_polynomial_and_moving_orientation():
    fn=lambda v:rule.two_panel(lambda x:1+x**3,v[0],v[1],absolute_tolerance=1e-10,relative_tolerance=1e-10).value
    v=jnp.array([.2,1.3]);expected=v[1]-v[0]+(v[1]**4-v[0]**4)/4
    np.testing.assert_allclose(fn(v),expected,rtol=2e-15)
    np.testing.assert_allclose(fn(v[::-1]),-expected,rtol=2e-15)
    np.testing.assert_allclose(jax.grad(fn)(v),jnp.array([-1-v[0]**3,1+v[1]**3]),rtol=3e-15)


def test_bounded_rule_refuses_unresolved_numerics():
    r=rule.two_panel(lambda x:jnp.sin(100*x),0.,1.,absolute_tolerance=1e-14,relative_tolerance=1e-14)
    assert not r.defined and jnp.isnan(r.value)


def test_kovalenko_scale_threshold_and_literal_species_count():
    a=model.prediction(GRID,P,20.,.2,**OPTS)
    assert a.value_status[0]==Status.OK
    q={**P,'charm':{**P['charm'],'Scale-LambdaP':2*P['charm']['Scale-LambdaP']}}
    np.testing.assert_allclose(model.prediction(GRID,q,20.,.2,**OPTS).values,2*a.values,rtol=2e-15)
    free=model.prediction(GRID,P,20.,.2,**OPTS,assume_free_nucleon=True)
    np.testing.assert_allclose(a.values,6*free.values,rtol=2e-15)
    assert model.prediction(GRID,P,.1,.2,**OPTS).value_status[0]==Status.PHYSICAL_ZERO
    assert model.prediction(GRID,P,20.,0.,**OPTS).value_status[0]==Status.UNSUPPORTED
    bad={**P,'charm':{**P['charm'],'Mo':jnp.nan}}
    assert model.prediction(GRID,bad,.1,.2,**OPTS).value_status[0]==Status.INVALID_INPUT


def test_moving_pdf_lower_bound_derivative():
    def fn(x):
        p={**P,'charm':{**P['charm'],'Mo':x[0],'Res-DeltaM-Lambda':x[1]}}
        return model.prediction(GRID,p,20.,.2,**OPTS).values[0]
    v=jnp.array([np.sqrt(.1),.56]);d=jnp.array([.02,-.03]);_,ad=jax.jvp(fn,(v,),(d,));h=1e-4
    fd=(fn(v-2*h*d)-8*fn(v-h*d)+8*fn(v+h*d)-fn(v+2*h*d))/(12*h)
    np.testing.assert_allclose(ad,fd,rtol=2e-7)


def test_native_qag_tolerance_and_initial_roundoff_rejections():
    bad=rule.two_panel(lambda x:jnp.asarray(0.),0.,1.,absolute_tolerance=0.,relative_tolerance=1e-20)
    assert not bad.defined and jnp.isnan(bad.value)
    rounded=rule.two_panel(lambda x:jnp.asarray(1.),0.,1.,absolute_tolerance=1e-18,relative_tolerance=1e-18)
    assert not rounded.defined and jnp.isnan(rounded.value)
