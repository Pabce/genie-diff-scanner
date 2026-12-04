import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import qel_form_factors as qel

FIXTURE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/qel-form-factors/qualified-v1/fixtures.json'
DATA=json.loads(FIXTURE.read_text())


@pytest.mark.parametrize('provider',qel.PROVIDERS)
def test_native_nonstrange_provider_values(provider):
    i=qel.PROVIDERS.index(provider);pairs=[(r,v) for r,v in zip(DATA['rows'],DATA['native']) if r[0]==i]
    mass=jnp.array([DATA['meta']['masses'][str(r[2])] for r,v in pairs]);q=jnp.array([r[5] for r,v in pairs])
    actual=jax.jit(lambda x:qel.form_factors(provider,DATA['parameters'][provider],x,mass))(q)
    np.testing.assert_allclose(actual,[v for r,v in pairs],rtol=3e-12,atol=2e-13)


def test_native_nc_convention_and_initial_mass_pseudoscalar_are_retained():
    p=DATA['parameters']['LwlynSmithNC'];cc={k:p[k] for k in qel.parameter_keys('LwlynSmithCC')}
    a=qel.form_factors('LwlynSmithCC',cc,.2,.938);b=qel.form_factors('LwlynSmithNC',p,.2,.938)
    np.testing.assert_allclose(b[2:],.5*a[2:])
    # MK tau uses the mean PDG mass; Fp still uses the hit mass.
    p=DATA['parameters']['MKCC'];a=qel.form_factors('MKCC',p,.2,.9);b=qel.form_factors('MKCC',p,.2,1.)
    np.testing.assert_allclose(a[:3],b[:3],rtol=0,atol=0)
    np.testing.assert_allclose(a[3]/b[3],.9**2)


def test_xml_jvp_vjp_and_native_singular_domain():
    provider='LwlynSmithNC';keys=qel.parameter_keys(provider);p=DATA['parameters'][provider];x=jnp.array([p[k] for k in keys])
    fn=lambda v:qel.form_factors(provider,dict(zip(keys,v)),jnp.array([.02,.2,1.]),.939565413)
    direction=jnp.linspace(.001,.01,len(keys));weights=jnp.arange(12.).reshape(3,4)
    _,jvp=jax.jvp(fn,(x,),(direction,));_,vjp=jax.vjp(fn,x)
    np.testing.assert_allclose(jnp.sum(jvp*weights),jnp.dot(direction,vjp(weights)[0]),rtol=2e-13)
    assert jnp.isnan(qel.form_factors(provider,{**p,'AnomMagnMoment-P':0.},.2,.938)[1])
    assert jnp.isnan(qel.form_factors(provider,{**p,'QEL-Ma':0.},.2,.938)).all()
    for q in (-.1,jnp.inf,jnp.nan):assert jnp.isnan(qel.form_factors(provider,p,q,.938)).all()
    with pytest.raises(ValueError):qel.form_factors(provider,{**p,'SU3-D':.8},.2,.938)


def test_all_active_provider_xml_columns_have_independent_native_receipts():
    d=json.loads(FIXTURE.with_name('summary.json').read_text());assert d['state']=='passed'
    for provider in qel.PROVIDERS:
        checks=[r for r in d['xml_checks'] if r['provider']==provider]
        assert len(checks)==2*len(qel.parameter_keys(provider))
        assert {r['key'] for r in checks}==set(qel.parameter_keys(provider))
