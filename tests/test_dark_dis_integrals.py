import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.models import dark_dis_integrals as model,dark_dis

ROOT=Path(__file__).resolve().parents[1]

def fixture():
    saved=json.loads((ROOT/'audit/full-port-execution-2026-10-31/dark-dis/pilot-v2/Velocity0-chiral-inputs.json').read_text())
    return prepare(load(saved['asset_path'])),saved['parameters']


def test_angular_inverse_reproduces_both_native_edges():
    for energy in (.2,2.,20.):
        for w in (1.1,1.4):
            _,hi,lo,qhi=dark_dis.support_limits(energy,w,hit_mass=.938272081,dark_mass=.1,neutron_mass=.939565413,photon_test_mass=1e-6,epsilon=1e-6)
            if w>=hi or lo<0:continue
            for q in (float(lo),float(qhi)):
                if q==1e-4:continue
                actual=float(model.maximum_w_squared(energy,q,hit_mass=.938272081,dark_mass=.1))
                np.testing.assert_allclose(actual,w*w,rtol=2e-11)


def test_exact_xy_jacobian_constant_density_integral():
    grid,p=fixture();m=.938272081;e=20.;wb=(1.4,1.8);qb=(.5,1.2)
    x,y,weights,valid=model.nodes(grid,p,e,hit_mass=m,dark_mass=.1,neutron_mass=.939565413,photon_test_mass=1e-6,epsilon=1e-6,w_bounds=wb,q2_bounds=qb,q_order=8,x_order=8)
    q=2*m*e*x*y;w=jnp.sqrt(m*m+2*m*e*y*(1-x))
    # dxdy = W/[M E (W²-M²+Q²)] dW dQ²; Q² integral is analytic.
    from scipy.integrate import quad
    expected=quad(lambda ww:ww/(m*e)*np.log((ww*ww-m*m+qb[1])/(ww*ww-m*m+qb[0])),*wb,epsabs=1e-13)[0]
    assert valid;np.testing.assert_allclose(jnp.sum(weights),expected,rtol=2e-11)
    nonzero=np.asarray(weights)>0
    assert np.all(np.asarray(w)[nonzero]>wb[0]) and np.all(np.asarray(w)[nonzero]<wb[1])
    assert np.all(np.asarray(q)[nonzero]>qb[0]) and np.all(np.asarray(q)[nonzero]<qb[1])


def test_panels_preserve_empty_and_invalid_domains():
    grid,p=fixture();opts=dict(hit_mass=.938272081,dark_mass=.1,neutron_mass=.939565413,photon_test_mass=1e-6,epsilon=1e-6,w_bounds=(1.4,1.8),q2_bounds=(.5,1.2),q_order=2,x_order=2)
    _,_,weight,valid=model.nodes(grid,p,.100001,**opts)
    assert valid and jnp.sum(weight)==0
    _,_,_,valid=model.nodes(grid,p,20.,**{**opts,'w_bounds':(1.8,1.4)})
    assert not valid
    with pytest.raises(ValueError):model.nodes(grid,p,20.,**{**opts,'q_order':1})


def test_moving_pdf_panel_tangents_cancel_for_constant_integrand():
    grid,p=fixture()
    def volume(v):
        changed={g:dict(d) for g,d in p.items()}
        changed['structure']['BY-A']=v[0];changed['pdf']['PDF-Q2min']=v[1]
        _,_,weights,_=model.nodes(grid,changed,20.,hit_mass=.938272081,dark_mass=.1,neutron_mass=.939565413,photon_test_mass=1e-6,epsilon=1e-6,w_bounds=(1.4,1.8),q2_bounds=(.5,1.2),q_order=6,x_order=6)
        return jnp.sum(weights)
    tangent=jax.grad(volume)(jnp.array([p['structure']['BY-A'],p['pdf']['PDF-Q2min']]))
    np.testing.assert_allclose(tangent,0,atol=2e-13)


@pytest.mark.parametrize('bad_status',[3,5,7])
def test_finite_unqualified_or_failed_child_cannot_be_accepted(monkeypatch,bad_status):
    from genie_diff_scanner.core.contracts import Prediction
    grid,p=fixture()
    def child(*args,**kwargs):return Prediction(jnp.array([1.]),jnp.array([bad_status]),jnp.array([bad_status]),jnp.array([jnp.nan]))
    monkeypatch.setattr(model.dark_dis,'prediction',child)
    result=model.integral(grid,p,20.,w_bounds=(1.4,1.8),q2_bounds=(.5,1.2),q_order=2,x_order=2,hit_mass=.938272081,dark_mass=.1,neutron_mass=.939565413,photon_test_mass=1e-6,epsilon=1e-6)
    assert result.value_status[0]==bad_status and jnp.isnan(result.values[0])


def test_physical_zero_child_is_preserved(monkeypatch):
    from genie_diff_scanner.core.contracts import Prediction,Status
    grid,p=fixture()
    def child(*args,**kwargs):return Prediction(jnp.array([0.]),jnp.array([Status.PHYSICAL_ZERO]),jnp.array([Status.UNQUALIFIED]),jnp.array([jnp.nan]))
    monkeypatch.setattr(model.dark_dis,'prediction',child)
    result=model.integral(grid,p,20.,w_bounds=(1.4,1.8),q2_bounds=(.5,1.2),q_order=2,x_order=2,hit_mass=.938272081,dark_mass=.1,neutron_mass=.939565413,photon_test_mass=1e-6,epsilon=1e-6)
    assert result.value_status[0]==Status.PHYSICAL_ZERO and result.values[0]==0
