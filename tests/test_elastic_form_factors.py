"""Native fixtures plus analytic boundary identities; no GENIE installation."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models.elastic_form_factors import (elastic_form_factors,axial_form_factor,elastic_parameter_keys,validate_parameters,z_coefficients,transverse_enhancement)

FIXTURE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/elastic/qualified-fixtures.json'

def params(family,model):
    return next(x['parameters'] for x in json.loads(FIXTURE.read_text())['models'] if x['family']==family and x['model']==model)

@pytest.mark.parametrize('model',['Dipole','Galster','BBA03','BBA05','BBA07','ZExp'])
def test_normalization_and_xml_parameter_set(model):
    p=params('elastic',model);validate_parameters(p,elastic_parameter_keys(model))
    v=np.asarray(elastic_form_factors(model,p,0.,.938272081))
    expected=[1.,2.793,0.,-1.913042]
    np.testing.assert_allclose(v,expected,rtol=2e-12,atol=2e-12)
    assert np.isnan(np.asarray(elastic_form_factors(model,p,-.1,.938272081))).all()
    with pytest.raises(ValueError):validate_parameters(dict(p,unsupported=1.),elastic_parameter_keys(model))

@pytest.mark.parametrize('q4',[True,False])
def test_z_coefficients_constraints_and_live_shape(q4):
    a=jnp.array([2.3,-.6,-3.8,2.3]);f0=-1.267;t0=-.28;tc=.1764
    full=z_coefficients(a,f0,t0,tc,q4_limit=q4)
    z0=(np.sqrt(tc)-np.sqrt(tc-t0))/(np.sqrt(tc)+np.sqrt(tc-t0))
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(z0,full),f0,atol=1e-13)
    if q4:
        for n in range(4):
            np.testing.assert_allclose(np.polynomial.polynomial.polyval(1.,np.polynomial.polynomial.polyder(full,n)),0.,atol=3e-11)
    def fn(x):return z_coefficients(a,f0,x,tc,q4_limit=q4)
    ad=np.asarray(jax.jacfwd(fn)(t0));fd=np.asarray((fn(t0+1e-5)-fn(t0-1e-5))/2e-5)
    np.testing.assert_allclose(ad,fd,atol=2e-7,rtol=1e-7)
    assert np.max(abs(ad))>.5


def test_running_axial_mass_only_a_greater_than_two():
    p=params('axial','MArun')
    for a in (1,2):
        v=axial_form_factor('MArun',p,.4,energy=.7,target_a=a)
        np.testing.assert_allclose(v,axial_form_factor('Dipole',p,.4),atol=1e-15)
        assert float(jax.grad(lambda e:axial_form_factor('MArun',dict(p,**{'QEL-E0':e}),.4,energy=.7,target_a=a))(p['QEL-E0']))==0.
    assert float(axial_form_factor('MArun',p,.4,energy=.7,target_a=12))<float(axial_form_factor('Dipole',p,.4))


def test_dipole_zero_mass_has_native_value_and_smooth_ad_limit():
    from genie_diff_scanner.models.elastic_form_factors import _dipole
    q = jnp.array([1e-4, .1, 1.])
    fn = lambda mass: _dipole(q, mass)
    for evaluate in (fn, jax.jit(fn)):
        np.testing.assert_array_equal(evaluate(0.), jnp.zeros(3))
        np.testing.assert_array_equal(jax.jacfwd(evaluate)(0.), jnp.zeros(3))
        np.testing.assert_array_equal(jax.jacrev(evaluate)(0.), jnp.zeros(3))
    assert np.isnan(float(_dipole(0., 0.)))
    assert np.isnan(float(jax.jit(_dipole)(0., 0.)))
    axial = dict(params('axial', 'Dipole'), **{'QEL-Ma': 0.})
    np.testing.assert_array_equal(axial_form_factor('Dipole', axial, q), jnp.zeros(3))
    elastic = dict(params('elastic', 'Dipole'), **{'QEL-Mv': 0.})
    np.testing.assert_array_equal(elastic_form_factors('Dipole', elastic, q, .938272081), jnp.zeros((3,4)))


def test_transverse_zero_amplitude_has_live_derivative():
    ff=jnp.array([1.,2.793,0.,-1.913042]);q=.3;b=.4
    ad=jax.jacfwd(lambda a:transverse_enhancement(ff,q,a,b))(0.)
    np.testing.assert_allclose(ad,[0.,2.793*.5*q*np.exp(-q/b),0.,-1.913042*.5*q*np.exp(-q/b)],atol=1e-15)
    np.testing.assert_array_equal(transverse_enhancement(ff,q,2.,0.),ff)


def test_bba03_join_is_continuous_but_not_a_globally_smooth_parameter():
    p=params('elastic','BBA03');cut=p['BBA03-Q2Max']
    left=elastic_form_factors('BBA03',p,cut-1e-8,.938272081)[0]
    right=elastic_form_factors('BBA03',p,cut+1e-8,.938272081)[0]
    assert abs(float(left-right)) < 5e-11
    def fn(x):return elastic_form_factors('BBA03',dict(p,**{'BBA03-Q2Max':x}),cut,.938272081)[0]
    h=1e-4
    assert abs(float((fn(cut+h)-fn(cut))/h)-float((fn(cut)-fn(cut-h))/h))>1e-5


@pytest.mark.parametrize('family,model',[('elastic',m) for m in ('Dipole','Galster','BBA03','BBA05','BBA07','ZExp')]+[('axial',m) for m in ('Dipole','MArun','ZExp')])
def test_fresh_native_oracle_regression(family,model):
    fixture=next(x for x in json.loads(FIXTURE.read_text())['models'] if x['family']==family and x['model']==model)
    rows=fixture['native_rows'];p=fixture['parameters'];q=jnp.array([r['q2'] for r in rows])
    masses=jnp.array([fixture['proton_mass'] if r['hit']==2212 else fixture['neutron_mass'] for r in rows])
    if family=='elastic':
        actual=elastic_form_factors(model,p,q,masses)
    else:
        actual=jnp.stack([axial_form_factor(model,p,r['q2'],energy=r['energy'],target_a=12 if r['target']==1000060120 else 1) for r in rows])[:,None]
    np.testing.assert_allclose(actual,[r['value'] for r in rows],rtol=5e-10,atol=3e-11)



def test_native_zero_proton_moment_singularities_are_not_cancelled_away():
    p=params('elastic','BBA07');p['AnomMagnMoment-P']=0.
    f=elastic_form_factors('BBA07',p,.2,.939565413)
    assert np.isfinite(f[:3]).all() and np.isnan(f[3])
    p=params('elastic','BBA03');p['AnomMagnMoment-P']=0.;cut=p['BBA03-Q2Max']
    assert np.isfinite(elastic_form_factors('BBA03',p,cut,.939565413)).all()
    assert np.isnan(elastic_form_factors('BBA03',p,cut+.1,.939565413)[0])
    assert np.isfinite(elastic_form_factors('BBA03',p,cut+.1,.939565413)[1:]).all()
