"""Independent constant-density checks of live stored-W partition surfaces."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
from genie_diff_scanner.core import Current
from genie_diff_scanner.models import dis_integrals as di
from test_dis_general import P
from test_res_dis import grid


def projected(cut,**bounds):
    e=10.;m=.938272081
    x,y,w,valid=di.nodes(grid(),P,e,family='QPM',mass=m,lepton_mass=.1056583745,current=Current.CC,
        q2_bounds=(.2,.4),w_bounds=(1.2,1.8),w_splits=jnp.atleast_1d(cut),q_order=12,x_order=12,log_panels=2,**bounds)
    stored_w2=m*m+2*m*e*y*(1-x)
    return jnp.where(valid,jnp.sum(jnp.where(stored_w2<cut*cut,w,0.)),jnp.nan)


def test_moving_w_jump_matches_analytic_measure_and_boundary_derivative():
    cut=1.53;m=.938272081;e=10.
    antiderivative=lambda q,a:(a+q)*np.log(a+q)-(a+q)
    area=lambda a:antiderivative(.4,a)-antiderivative(.2,a)
    expected=(area(cut*cut-m*m)-area(1.2**2-m*m))/(2*m*e)
    derivative=cut/(m*e)*np.log((cut*cut-m*m+.4)/(cut*cut-m*m+.2))
    value,grad=jax.jit(jax.value_and_grad(projected))(cut)
    np.testing.assert_allclose(value,expected,rtol=3e-11,atol=1e-15)
    np.testing.assert_allclose(grad,derivative,rtol=3e-10,atol=1e-14)


def test_w_intersections_with_xy_bins_match_independent_q_integral():
    e=10.;m=.938272081;xb=(.12,.25);yb=(.04,.08)
    def reference(cut):
        def density(q):
            lo=max(xb[0],q/(cut*cut-m*m+q),q/(2*m*e*yb[1]))
            hi=min(xb[1],q/(1.2**2-m*m+q),q/(2*m*e*yb[0]))
            return max(0.,np.log(hi/lo))/(2*m*e)
        return quad(density,.2,.4,epsabs=1e-13,epsrel=1e-11,limit=200)[0]
    cut=1.41;fn=lambda w:projected(w,x_bounds=xb,y_bounds=yb)
    value,grad=jax.jit(jax.value_and_grad(fn))(cut)
    np.testing.assert_allclose(value,reference(cut),rtol=2e-9,atol=1e-13)
    for step in (1e-5,2.5e-6):
        fd=(reference(cut+step)-reference(cut-step))/(2*step)
        np.testing.assert_allclose(grad,fd,rtol=3e-7,atol=1e-10)


def test_nonfinite_w_surface_is_invalid():
    *_,valid=di.nodes(grid(),P,10.,family='QPM',mass=.938272081,lepton_mass=.1056583745,
        current=Current.CC,w_splits=jnp.asarray([jnp.nan]))
    assert not valid
