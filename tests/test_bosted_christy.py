"""Independent response identities using an explicit portable Fit fixture."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as bc


def fixture():
    path=Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/bosted-christy/response-pilot-v1/fixture.json'
    header=json.loads(path.read_text())['native'][0]
    return {k:jnp.asarray(v) for k,v in header['response_parameters'].items()},bc.Constants(**header['constants'])


def test_transverse_amplitude_homogeneity_and_deuterium_selector():
    p,c=fixture();q=.3;w=1.7
    for d in (False,True):
        key=bc.PREFIX+('ResAT0D' if d else 'ResAT0p')
        fn=lambda v:bc.sigma_resonance(p|{key:v},q,w,constants=c,is_deuterium=d)
        a=fn(p[key]);b=fn(2*p[key]);np.testing.assert_allclose(b,4*a,rtol=3e-15)
        np.testing.assert_allclose(jax.jvp(fn,(p[key],),(p[key],))[1],2*a,rtol=3e-14)
    np.testing.assert_array_equal(bc.sigma_resonance(p,q,w,constants=c,is_deuterium=True,polarization=1),
                                  bc.sigma_resonance(p,q,w,constants=c,is_deuterium=True,polarization=0))


def test_nonresonance_normalizations_are_linear_with_signed_coefficients():
    p,c=fixture()
    for d in (False,True):
        suffix='D' if d else 'p';changed=dict(p)
        for i in (1,2):
            key=bc.PREFIX+'NRXSecT'+str(i)+suffix
            changed[key]=p[key].at[0].multiply(3.)
        a=bc.sigma_nonresonance(p,.8,1.6,constants=c,is_deuterium=d)
        b=bc.sigma_nonresonance(changed,.8,1.6,constants=c,is_deuterium=d)
        np.testing.assert_allclose(b,3*a,rtol=3e-15)


def test_inactive_closed_eta_channel_has_finite_zero_derivative():
    p,c=fixture();key=bc.PREFIX+'Meta'
    fn=jax.jit(lambda eta:bc.sigma_resonance(p|{key:eta},.3,1.1,constants=c))
    # W1.1 lies below eta threshold but reference resonances remain open.
    assert np.isfinite(fn(p[key])) and np.isfinite(jax.grad(fn)(p[key]))
    # The eta mass remains in the reference momentum, but the closed numerator
    # suppresses the entire eta contribution; other channels do not read it.
    np.testing.assert_array_equal(jax.grad(fn)(p[key]),0.)
