"""Retained-removal measure invariants; numerical/native qualification is separate."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_high_energy as h,nuclear_qel_stationary as s
from genie_diff_scanner.models import nuclear_general as n,nuclear_qel_local as l,nuclear_qel_com as q
from genie_diff_scanner.core.contracts import Prediction,Status


def fixture():
    root=Path(__file__).resolve().parents[1]
    path=root/'audit/full-port-execution-2026-10-31/nuclear-qel-stationary/pilot-v1/native.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    meta,row=rows[0],rows[12]
    from genie_diff_scanner.models import free_weak as w
    p={key:float(value['value']) for group in ('registry','elastic_registry','axial_registry')
       for key,value in meta[group].items() if key in w.cc_parameter_keys()}
    medium=l.Medium(row['nucleus_mass'],row['remnant_mass'],row['isobar_mass'],meta['local_hbarc'],meta['pauli_hbarc'])
    state=s.State(*(row[key] for key in ('removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')))
    return p,medium,state,q.Spec(n.Target(12,6,True),14),meta


def test_constant_removal_reduces_exactly_and_histogram_controls_are_inactive():
    p,medium,state,spec,meta=fixture();local=n.LocalParameters(1.0005,.70037,.2)
    rs=h.RemovalSpec(n.HistogramSpec.at(local.pmax),force_positive=True)
    rp=h.RemovalParameters(.0317);options={key:meta[key] for key in ('gf','pion_mass','q2_min')}
    expected=s.integral(p,state,spec,12.,order=32,**options).total
    fn=lambda src:h.expectation(p,local._replace(src_fraction=src),rp,medium,spec,rs,12.,momentum_order=4,**options).total
    actual,derivative=jax.jit(jax.value_and_grad(fn))(.2)
    np.testing.assert_allclose(actual,expected,rtol=2e-14)
    assert float(derivative)==0.


def test_latent_removal_second_moment_matches_closed_bin_integrals(monkeypatch):
    p,medium,state,spec,_=fixture();local=n.LocalParameters(1.0005,.70037,.2)
    rs=h.RemovalSpec(n.HistogramSpec.at(local.pmax),momentum_dependent=True,force_positive=True)
    rp=h.RemovalParameters(.0317)
    def polynomial(parameters,current,*args,**kwargs):
        assert isinstance(current,s.State) and not hasattr(current,'momentum')
        return Prediction(jnp.atleast_1d(current.removal**2),jnp.array([Status.OK]),
                          jnp.array([Status.UNQUALIFIED]),jnp.array([jnp.nan]))
    monkeypatch.setattr(s,'integral',polynomial)
    mass=.939565413;kf=n.local_fermi_momentum(0.,spec.target,hbarc=medium.local_hbarc)
    hist=n.local_histogram(local,kf,rs.histogram)
    low,high,prob,acceptance=n.positive_removal_histogram(hist,kf,mass,rp.removal,momentum_dependent=True)
    low,high,prob=map(np.asarray,(low,high,prob));active=prob>0;low,high,prob=low[active],high[active],prob[active]
    primitive=lambda x:.5*(x*np.sqrt(mass*mass+x*x)+mass*mass*np.arcsinh(x/mass))
    mean_energy=np.sum(prob*(primitive(high)-primitive(low))/(high-low))
    mean_p2=np.sum(prob*(high*high+high*low+low*low)/3)
    constant=np.sqrt(mass*mass+float(kf)**2)+rp.removal
    expected=constant*constant+mass*mass+mean_p2-2*constant*mean_energy
    result=jax.jit(lambda:h.expectation(p,local,rp,medium,spec,rs,12.,momentum_order=32))()
    np.testing.assert_allclose(result.total,expected,rtol=2e-10,atol=3e-14)
    np.testing.assert_allclose(result.positive_removal_acceptance,acceptance,rtol=2e-14)
    assert not np.isclose(float(result.total),(constant-mass)**2,rtol=1e-3)


def test_invalid_latent_measure_is_not_hidden_by_constant_removal():
    p,medium,_,spec,_=fixture();local=n.LocalParameters(1.0005,1.2,.2)
    rs=h.RemovalSpec(n.HistogramSpec.at(local.pmax))
    result=jax.jit(lambda:h.expectation(p,local,h.RemovalParameters(.0317),medium,spec,rs,12.,momentum_order=4))()
    assert int(result.prediction.value_status[0])==Status.INVALID_INPUT
    assert np.isnan(result.total)


def test_raw_zero_value_keeps_gradient_unqualified():
    p,medium,_,spec,_=fixture();p={**p,'QEL-CC-XSecScale':0.}
    local=n.LocalParameters(1.0005,.70037,.2);rs=h.RemovalSpec(n.HistogramSpec.at(local.pmax))
    fn=lambda scale:h.expectation({**p,'QEL-CC-XSecScale':scale},local,h.RemovalParameters(.0317),medium,spec,rs,12.,momentum_order=4)
    result=jax.jit(fn)(0.)
    assert float(result.total)==0. and int(result.prediction.gradient_status[0])==Status.UNQUALIFIED
    assert np.isnan(result.prediction.errors[0])
    assert float(jax.jit(jax.grad(lambda scale:fn(scale).total))(0.))>0.
