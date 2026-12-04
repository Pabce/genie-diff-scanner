"""Structural free-target contracts independent of the forthcoming native grid."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_xsec as m


def fixture():
    root=Path(__file__).resolve().parents[1]
    meta=json.loads((root/'audit/full-port-execution-2026-10-31/bosted-christy/response-pilot-v1/fixture.json').read_text())['native'][0]
    p={k:jnp.asarray(v) for k,v in meta['response_parameters'].items()}
    p.update({r.PREFIX+k:v for k,v in dict(PM=.938272081,Wmin=0.,Wmax=10.,Q2min=0.,Q2max=100.).items()})
    return p,m.Constants(r.Constants(**meta['constants']),.007297352533285885)


def fake_responses(monkeypatch,zero=False):
    def resonance(p,q,w,*,constants,polarization=0,is_deuterium=False):
        return jnp.zeros_like(jnp.asarray(q)+jnp.asarray(w))+(0. if zero else 3. if is_deuterium else 1. if polarization else 2.)
    monkeypatch.setattr(r,'sigma_resonance',resonance)
    monkeypatch.setattr(r,'sigma_nonresonance',lambda p,q,w,**kw:jnp.zeros_like(jnp.asarray(q)+jnp.asarray(w)))


def test_target_neutron_subtraction_uses_proton_longitudinal_ratio(monkeypatch):
    fake_responses(monkeypatch);p,c=fixture()
    proton=m.raw_free(p,5.,1.4,.3,target_z=1,constants=c)[0]
    neutron=m.raw_free(p,5.,1.4,.3,target_z=0,constants=c)[0]
    np.testing.assert_allclose(neutron,2*proton,rtol=2e-15)
    for probe in (11,-11):
        np.testing.assert_allclose(m.density(p,5.,1.4,.3,target_z=0,probe=probe,constants=c).value,neutron)


def test_native_lab_measure_converts_to_unit_cosine(monkeypatch):
    fake_responses(monkeypatch);p,c=fixture();e,w,q=5.,1.4,.3;mass=p[r.PREFIX+'PM'];mp=p[r.PREFIX+'MP']
    nu=(w*w-mass*mass+q)/(2*mass);ep=e-nu;costheta=1-q/(2*e*ep)
    w1=2*(w*w-mp*mp)/(8*np.pi**2*c.alpha*mass);w2=1.5*w1/(1+nu*nu/q)
    lab=4*ep*ep*c.alpha*c.alpha/q**2*(w1*(1-costheta)+w2*(1+costheta)/2)
    value=m.raw_free(p,e,w,q,target_z=1,constants=c)[0]
    np.testing.assert_allclose(value*(2*mass*e*ep/w),2*np.pi*lab,rtol=2e-15)


def test_cut_zero_is_distinct_from_uninitialized_low_w_and_malformed_input(monkeypatch):
    fake_responses(monkeypatch);p,c=fixture();kw=dict(target_z=1,probe=11,constants=c)
    assert np.isnan(m.density(p,5.,1.,.3,**kw).value)
    restricted=p|{r.PREFIX+'Wmin':1.1}
    result=m.density(restricted,5.,1.,.3,**kw)
    assert result.value==0 and result.value_status==Status.PHYSICAL_ZERO
    assert jax.grad(lambda x:m.density(restricted|{r.PREFIX+'MP':x},5.,1.,.3,**kw).value)(p[r.PREFIX+'MP'])==0
    for bad in (np.nan,np.inf,-np.inf):
        assert np.isnan(m.density(p,bad,1.,.3,**kw).value)
    assert np.isnan(m.density(p|{r.PREFIX+'Wmin':np.nan},5.,1.,.3,**kw).value)


def test_native_sigma_t_zero_has_no_cancelled_finite_extension(monkeypatch):
    fake_responses(monkeypatch,zero=True);p,c=fixture()
    result=m.density(p,5.,1.4,.3,target_z=0,probe=11,constants=c)
    assert np.isnan(result.value) and result.value_status==Status.UNQUALIFIED
    with pytest.raises(NotImplementedError):m.native_total()
