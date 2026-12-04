"""Independent geometry/measure tests; no numerical physics qualification."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_xsec as m,bosted_christy_integrals as integ
from test_bosted_christy_free import fixture


def constant_density(p,e,w,q,**kw):
    value=jnp.ones_like(jnp.asarray(w)+jnp.asarray(q))
    return m.Result(value,Status.OK,Status.UNQUALIFIED,jnp.nan)


def geometry():
    p,c=fixture();p.update({r.PREFIX+k:v for k,v in dict(Wmin=1.2,Wmax=1.8,Q2min=.1,Q2max=1.5).items()})
    return p,dict(energy=10.,target_z=1,probe=11,constants=c,w_bounds=(1.1,2.),q2_bounds=(.05,2.),w_order=8,q_order=10)


def test_constant_area_and_all_four_live_cut_derivatives(monkeypatch):
    monkeypatch.setattr(m,'density',constant_density);p,kw=geometry();keys=[r.PREFIX+k for k in ('Wmin','Wmax','Q2min','Q2max')]
    fn=lambda v:integ.supported_box(p|dict(zip(keys,v)),**kw).value
    vector=jnp.array([p[k] for k in keys]);np.testing.assert_allclose(fn(vector),.6*1.4,rtol=2e-13)
    np.testing.assert_allclose(jax.jacfwd(fn)(vector),[-1.4,1.4,-.6,.6],rtol=2e-13,atol=2e-13)
    direction=jnp.array([.03,-.02,.01,-.04]);_,jvp=jax.jvp(fn,(vector,),(direction,));_,pull=jax.vjp(fn,vector)
    np.testing.assert_allclose(jvp,jnp.dot(pull(jnp.array(1.))[0],direction),rtol=2e-13,atol=2e-13)


def test_artificial_mass_knots_do_not_change_constant_area_at_aliases(monkeypatch):
    monkeypatch.setattr(m,'density',constant_density);p,kw=geometry()
    def fn(x):
        masses=jnp.asarray(p[r.PREFIX+'ResMass']).at[0].set(x).at[1].set(1.4)
        return integ.supported_box(p|{r.PREFIX+'ResMass':masses},**kw).value
    for x in (1.2,1.4,1.8,1.4-1e-7,1.4+1e-7):
        np.testing.assert_allclose(fn(x),.84,rtol=2e-13)
        np.testing.assert_allclose(jax.grad(fn)(x),0.,atol=2e-13)


def test_empty_valid_box_and_malformed_bounds_are_distinct(monkeypatch):
    monkeypatch.setattr(m,'density',constant_density);p,kw=geometry()
    empty=integ.supported_box(p|{r.PREFIX+'Wmin':2.2,r.PREFIX+'Wmax':2.4},**kw)
    assert empty.value==0 and empty.value_status==Status.PHYSICAL_ZERO
    bad=integ.supported_box(p,**(kw|{'w_bounds':(np.nan,2.)}))
    assert np.isnan(bad.value) and bad.value_status==Status.INVALID_INPUT
    undefined=integ.supported_box(p,**(kw|{'w_bounds':(1.,2.)}))
    assert np.isnan(undefined.value) and undefined.value_status==Status.UNQUALIFIED
