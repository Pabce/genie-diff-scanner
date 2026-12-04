import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import strange_kaon_azimuth as model
from genie_diff_scanner.core import Prediction,Status

def test_exact_periodic_quadratic_measure_and_coefficient_derivatives(monkeypatch):
    def polynomial(p,e,tl,tk,ct,phi,**kwargs):
        v=p[0]+p[1]*jnp.cos(phi)+p[2]*jnp.cos(phi)**2
        return Prediction(jnp.asarray([v]),jnp.asarray([Status.OK]),jnp.asarray([Status.UNQUALIFIED]),jnp.asarray([jnp.nan]))
    monkeypatch.setattr(model.density,'prediction',polynomial)
    def fn(p):return model.azimuth(p,2.,.6,.3,.96,reaction='NN',target=None,probe_pdg=14,hit_mass=1.,lepton_mass=.1,constants=None).values[0]
    p=jnp.asarray([2.,3.,4.]);np.testing.assert_allclose(fn(p),8*np.pi,rtol=2e-15)
    np.testing.assert_allclose(jax.jacfwd(fn)(p),[2*np.pi,0.,np.pi],rtol=2e-15,atol=1e-14)

def test_invalid_child_is_not_hidden_by_azimuth_sum(monkeypatch):
    def invalid(*args,**kwargs):return Prediction(jnp.asarray([jnp.nan]),jnp.asarray([Status.INVALID_INPUT]),jnp.asarray([Status.INVALID_INPUT]),jnp.asarray([jnp.nan]))
    monkeypatch.setattr(model.density,'prediction',invalid)
    r=model.azimuth({},2.,.6,.3,.96,reaction='NN',target=None,probe_pdg=14,hit_mass=1.,lepton_mass=.1,constants=None)
    assert r.value_status[0]==Status.INVALID_INPUT and np.isnan(r.values[0])
