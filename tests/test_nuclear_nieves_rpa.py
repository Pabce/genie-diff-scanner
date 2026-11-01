import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from diff_xsec.models import nuclear_nieves_rpa as r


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
