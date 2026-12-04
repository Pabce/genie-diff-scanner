"""Independent exact massive stationary map and distinct fit-mass contracts."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy_projection as p,bosted_christy_xsec as point,bosted_christy as r
from genie_diff_scanner.core.contracts import Status
from test_bosted_christy_free import fixture


def test_massive_map_inverse_and_independent_determinant():
    masses=dict(mass=.94,incident_mass=.3,final_mass=.2);e=3.;x=jnp.array([1.2,.8])
    fn=lambda v:jnp.stack(p.to_wq2(e,*v,**masses)[:2]);w,q,jac=p.to_wq2(e,*x,**masses)
    np.testing.assert_allclose(p.from_wq2(e,w,q,**masses),x,rtol=2e-15,atol=2e-15)
    det=abs(jnp.linalg.det(jax.jacfwd(fn)(x)));np.testing.assert_allclose(jac,det,rtol=2e-15)
    h=1e-5;columns=[(np.asarray(fn(x.at[k].add(h)))-np.asarray(fn(x.at[k].add(-h))))/(2*h) for k in range(2)]
    np.testing.assert_allclose(jac,abs(np.linalg.det(np.stack(columns,axis=1))),rtol=2e-8)


def test_projection_fit_mass_does_not_move_physical_coordinate_map(monkeypatch):
    params,c=fixture();masses=dict(mass=.94,incident_mass=.01,final_mass=.02);e=5.;ep,cos=p.from_wq2(e,1.4,.3,**masses)
    def fake(params,e,w,q,**kw):return point.Result(params[r.PREFIX+'PM']*w*q,Status.OK,Status.UNQUALIFIED,jnp.nan)
    monkeypatch.setattr(point,'density',fake)
    fn=lambda pm:p.outgoing_density(params|{r.PREFIX+'PM':pm},e,ep,cos,target_z=1,probe=-11,constants=c,**masses).value
    jac=p.to_wq2(e,ep,cos,**masses)[2]
    np.testing.assert_allclose(jax.grad(fn)(1.),1.4*.3*jac,rtol=2e-14)


def test_undefined_native_low_w_and_malformed_projection_stay_distinct():
    params,c=fixture();kw=dict(target_z=1,probe=11,constants=c,mass=.938272081,incident_mass=.0005109989461,final_mass=.0005109989461)
    ep,cos=p.from_wq2(5.,1.,.3,mass=kw['mass'],incident_mass=kw['incident_mass'],final_mass=kw['final_mass'])
    result=p.outgoing_density(params,5.,ep,cos,**kw);assert np.isnan(result.value) and result.value_status==Status.UNQUALIFIED
    for bad in (np.nan,np.inf,kw['final_mass']):
        result=p.outgoing_density(params,5.,bad,.9,**kw);assert np.isnan(result.value) and result.value_status==Status.INVALID_INPUT
    result=p.outgoing_density(params|{r.PREFIX+'PM':np.nan},5.,5.,-1.,**kw)
    assert np.isnan(result.value) and result.value_status==Status.INVALID_INPUT
