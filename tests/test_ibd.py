import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import ibd

FIXTURE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/ibd/qualification-v2/fixtures.json'
DATA=json.loads(FIXTURE.read_text())
P={k:DATA['meta']['registry'][k]['value'] for k in ibd.KEYS}


@pytest.mark.parametrize('probe,hit',[(-12,2212),(12,2112)])
def test_native_values_and_totals(probe,hit):
    pairs=[(r,v) for r,v in zip(DATA['rows'],DATA['native']) if r[2]==probe]
    points=[(r,v) for r,v in pairs if not r[5]]
    fn=jax.jit(lambda e,q:ibd.strumia_vissani_native_dq2(P,e,q,probe=probe,hit=hit))
    values=fn(jnp.array([r[3] for r,v in points]),jnp.array([r[4] for r,v in points]))
    np.testing.assert_allclose(values,[v for r,v in points],rtol=2e-11,atol=1e-28)
    totals=[(r,v) for r,v in pairs if r[5]]
    actual=jax.jit(jax.vmap(lambda e:ibd.strumia_vissani_integral(P,e,probe=probe,hit=hit)))(jnp.array([r[3] for r,v in totals]))
    np.testing.assert_allclose(actual,[v for r,v in totals],rtol=1e-7,atol=1e-28)


def test_raw_native_support_is_separate_and_binned_projection_is_live():
    e=.02;lo,hi,_=ibd.q2_limits(e)
    assert ibd.strumia_vissani_native_dq2(P,e,0)>0
    assert ibd.strumia_vissani_supported_dq2(P,e,0)==0
    edge=lo+.4*(hi-lo)
    actual=jax.grad(lambda upper:ibd.strumia_vissani_integral(P,e,q2_upper=upper))(edge)
    np.testing.assert_allclose(actual,ibd.strumia_vissani_native_dq2(P,e,edge),rtol=1e-11)
    total=ibd.strumia_vissani_integral(P,e)
    parts=ibd.strumia_vissani_integral(P,e,q2_upper=edge)+ibd.strumia_vissani_integral(P,e,q2_lower=edge)
    np.testing.assert_allclose(total,parts,rtol=1e-12)


def test_xml_jvp_vjp_and_energy_boundary_derivative():
    keys=ibd.KEYS;x=jnp.array([P[k] for k in keys]);direction=jnp.arange(1.,7.)*.01
    fn=lambda v:ibd.strumia_vissani_integral(dict(zip(keys,v)),.02)
    v,jvp=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x)
    np.testing.assert_allclose(jvp,jnp.dot(pull(jnp.asarray(1.))[0],direction),rtol=1e-12)
    h=1e-7
    energy=jax.grad(lambda e:ibd.strumia_vissani_integral(P,e))(.02)
    fd=(ibd.strumia_vissani_integral(P,.02+h)-ibd.strumia_vissani_integral(P,.02-h))/(2*h)
    np.testing.assert_allclose(energy,fd,rtol=1e-8)
    assert v>0


def test_invalid_inputs_thresholds_and_unsupported_selections():
    with pytest.raises(ValueError):ibd.strumia_vissani_native_dq2(P,.02,.001,probe=14)
    with pytest.raises(ValueError):ibd.strumia_vissani_native_dq2({**P,'FermiConstant':1e-5},.02,.001)
    for e in (0.,-1.,jnp.nan,jnp.inf):assert jnp.isnan(ibd.strumia_vissani_integral(P,e))
    assert ibd.strumia_vissani_integral(P,.001)==0
    assert jax.grad(lambda e:ibd.strumia_vissani_integral(P,e))(.001)==0
    assert ibd.strumia_vissani_integral(P,.5)==0
    assert jax.grad(lambda e:ibd.strumia_vissani_integral(P,e))(.5)==0
    assert jnp.isnan(ibd.strumia_vissani_integral({**P,'QEL-Ma':0.},.001))
    assert jnp.isnan(ibd.strumia_vissani_native_dq2(P,1e-7,1e-10,probe=12,hit=2112))
    assert jnp.isnan(ibd.strumia_vissani_integral(P,.02,q2_lower=.01,q2_upper=.001))
    assert not ibd.strumia_vissani_lepton_measure(P,.02,-.001).valid


def test_declared_native_gradient_receipt():
    d=json.loads(FIXTURE.with_name('summary.json').read_text())
    assert d['state']=='passed' and not d['full_P17_complete']
    assert {x['key'] for x in d['xml_checks']}==set(ibd.KEYS)
    assert len(d['xml_checks'])==12


def test_lepton_delta_measure_and_energy_bin_jacobian():
    e=.02;c=ibd.Constants();lo,hi,_=ibd.q2_limits(e)
    energy_at=lambda q:e+(-q+c.proton_mass**2-c.neutron_mass**2)/(2*c.proton_mass)
    low,high=energy_at(hi),energy_at(lo)
    np.testing.assert_allclose(ibd.strumia_vissani_energy_bin(P,e,low,high),ibd.strumia_vissani_integral(P,e),rtol=2e-11)
    upper=(low+high)/2
    m=ibd.strumia_vissani_lepton_measure(P,e,upper)
    assert m.valid and -1<=m.cosine<=1
    deriv=jax.grad(lambda u:ibd.strumia_vissani_energy_bin(P,e,low,u))(upper)
    np.testing.assert_allclose(deriv,m.dsigma_d_energy,rtol=2e-11)


@pytest.mark.parametrize('probe',[12,-12])
def test_oxygen_total_only_and_explicit_table(probe):
    path=FIXTURE.parents[1]/'oxygen-v2/tables.json'
    t=json.loads(path.read_text())[str(probe)]
    x,y=jnp.array(t['knots_GeV']),jnp.array(t['total_GeV_minus2'])
    fn=jax.jit(lambda e:ibd.oxygen_total({},e,probe=probe,knots=x,cross_sections=y))
    np.testing.assert_allclose(fn(x),y,rtol=2e-13,atol=1e-30)
    assert fn(.001)==0 and fn(.101)==0
    assert jnp.isnan(fn(jnp.nan))
    with pytest.raises(ValueError):ibd.oxygen_total({'scale':1},.02,probe=probe,knots=x,cross_sections=y)
    with pytest.raises(ValueError):ibd.oxygen_total({},.02,probe=14,knots=x,cross_sections=y)


def test_native_map_pdg_isotope_mismatch_is_explicit():
    o=1000080160;ref={o:'genie::KLVOxygenIBDPXSec/Default'}
    exact=ibd.select_native_ibd_model(o,refinements=ref,isotopes_use_same_model=False)
    assert exact.model==ref[o] and exact.matched_key==o
    native=ibd.select_native_ibd_model(o,refinements=ref,isotopes_use_same_model=True)
    assert native.model=='genie::StrumiaVissaniIBDPXSec/Default'
    assert native.matched_key is None and native.ignored_keys==(o,)
    with pytest.raises(ValueError):ibd.select_native_ibd_model(o,isotopes_use_same_model=1)


def test_projection_uses_phase_space_masses_separately_from_formula_constants():
    ps=ibd.PhaseSpace(electron_mass=.001);e=.02;ee=.018
    mi,mf=ps.proton_mass,ps.neutron_mass
    q=2*mi*(e-ee)+mi*mi-mf*mf
    expected_cos=(2*e*ee-ps.electron_mass**2-q)/(2*e*np.sqrt(ee*ee-ps.electron_mass**2))
    actual=ibd.strumia_vissani_lepton_measure(P,e,ee,phase_space=ps)
    np.testing.assert_allclose(actual.cosine,expected_cos,rtol=2e-13)
    np.testing.assert_allclose(actual.dsigma_d_energy,2*mi*ibd.strumia_vissani_supported_dq2(P,e,q,phase_space=ps),rtol=2e-13)
