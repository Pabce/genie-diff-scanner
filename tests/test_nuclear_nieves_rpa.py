import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_rpa as r


def test_native_delta_complex_branch_fixtures_eager_and_jit():
    base=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/nuclear-nieves/rpa-branches-v1'
    meta,*rows=map(json.loads,(base/'native.jsonl').read_text().splitlines())
    x=jnp.array([[v['q0'],v['momentum'],v['density'],v['kf']] for v in rows])
    expected=np.array([complex(*v['value']) for v in rows])
    f=jax.vmap(lambda y:r.delta_lindhard(*y,hbarc=meta['hbarc']).value)
    np.testing.assert_allclose(f(x),expected,rtol=3e-10,atol=1e-15)
    np.testing.assert_allclose(jax.jit(f)(x),expected,rtol=3e-10,atol=1e-15)
    assert np.all(np.imag(expected[:5])<0)


def test_positive_imaginary_is_retained_before_owning_veto():
    p=r.polarization(.005,.3,.12,.16,.02,.02,.938918747,hbarc=.1973269804,pion_mass=.13957018,is_neutrino=True)
    assert p.valid and p.imaginary>1e-6
    np.testing.assert_array_equal(p.coefficients,np.ones(3))


def test_invalid_density_never_becomes_unity_or_zero():
    for density in (-.1,jnp.nan,jnp.inf):
        p=r.polarization(.005,.3,density,.16,.02,.02,.938918747,hbarc=.1973269804,pion_mass=.13957018,is_neutrino=True)
        assert not p.valid and np.isnan(p.coefficients).all()
    z=r.delta_lindhard(.1,.3,.1,0.,hbarc=.1973269804)
    assert not z.valid and np.isnan(z.value)


def test_relativistic_fermi_log_has_finite_value_at_exact_endpoint():
    # At zero energy transfer, |q| = 2 kF makes both cancelling Fermi
    # factors zero. The value is continuous while its slope is singular.
    def response(momentum):
        return r.relativistic_lindhard(
            0., momentum, .25, .9375, hbarc=.1973269804, is_neutrino=True,
        )

    central = jax.jit(response)(.5)
    assert central.valid and central.tie
    nearby = [response(.5 + offset).value for offset in (-1e-10, 1e-10)]
    np.testing.assert_allclose(nearby, central.value, rtol=1e-7, atol=1e-13)


def test_delta_log_exact_endpoints_are_continuous():
    zeta = jax.jit(r._p_zeta)
    for endpoint in (-1., 1.):
        assert zeta(complex(endpoint)) == endpoint
        for offset in (-1e-10, 1e-10, 1e-10j):
            np.testing.assert_allclose(zeta(endpoint + complex(offset)), endpoint, atol=3e-9)


def test_real_lindhard_remains_finite_near_vanishing_density_limit():
    m, q = .9375, .125
    p = jnp.sqrt(q*q + 2*m*q)
    inputs = jnp.asarray([1e-10,1e-13,1e-16,0.])
    f = jax.jit(jax.vmap(lambda k:r.relativistic_lindhard(
        q,p,k,m,hbarc=.1973269804,is_neutrino=True,
    )))
    result = f(inputs)
    assert np.all(result.valid)
    np.testing.assert_allclose(result.value.real,0.,atol=3e-13)
