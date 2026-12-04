import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_weak_helicity as h
FIXTURE=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/weak-res/helicity-v1/fixtures.json'

@pytest.mark.parametrize('current',('CC','NCp','NCn'))
def test_all_resonance_amplitudes_against_independent_native_compute(current):
    d=json.loads(FIXTURE.read_text());i=('CC','NCp','NCn').index(current)
    pairs=[(r,v) for r,v in zip(d['rows'],d['native']) if r[0]==i]
    lam=jnp.array([r[2] for r,v in pairs]);f=jnp.array([r[3:] for r,v in pairs]);res=jnp.array([r[1] for r,v in pairs])
    ff=jnp.broadcast_to(f[:,None,:],(len(pairs),18,9))
    fn=jax.jit(lambda l:h.amplitudes(current,l,ff,sin2theta=jnp.sin(d['WeinbergAngle'])**2)[jnp.arange(len(pairs)),res])
    np.testing.assert_allclose(fn(lam),[v for r,v in pairs],rtol=2e-12,atol=8e-14)

def test_polynomial_origin_derivatives_and_jvp_vjp():
    f=jnp.arange(162.).reshape(18,9)*.01
    for current in ('CC','NCp','NCn'):
        fn=lambda x:h.amplitudes(current,x[0],f,sin2theta=x[1])
        origin=jnp.array([0.,0.]);jac=jax.jacfwd(fn)(origin)
        assert jnp.isfinite(jac).all()
        delta=1e-5
        np.testing.assert_allclose(jac[...,0],(fn(origin.at[0].add(delta))-fn(origin.at[0].add(-delta)))/(2*delta),rtol=1e-11,atol=1e-11)
        x=jnp.array([.7,.2]);direction=jnp.array([.1,-.03]);weight=jnp.arange(108.).reshape(18,6)
        _,jvp=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x)
        np.testing.assert_allclose(jnp.sum(jvp*weight),jnp.dot(pull(weight)[0],direction),rtol=2e-13)

def test_source_polynomial_manifest_and_independent_native_receipt():
    d=json.loads(FIXTURE.with_name('summary.json').read_text());assert d['state']=='passed'
    assert not d['cross_section_qualification']
    assert d['coefficient_counts']=={'CC':142,'NCp':210,'NCn':206}
    assert len(d['xml_checks'])==2 and d['lambda_derivative_rows']==432
