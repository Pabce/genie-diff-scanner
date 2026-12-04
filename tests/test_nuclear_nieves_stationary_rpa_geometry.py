import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_nieves_stationary_rpa_geometry as g


def test_interface_satisfies_native_log_factors_and_occupancy_join():
 mi,mf,k=.939565413,.938272081,.26002652562632317;m=(mi+mf)/2
 result=g.interfaces(.034,1.6,mi,mf,k,m)
 assert result.valid and not result.boundary and np.count_nonzero(result.active)==1
 u=float(np.asarray(result.roots)[np.asarray(result.active)][0]);q=np.sqrt(u*u+2*mi*u+mi*mi-mf*mf);ef=np.hypot(m,k)
 errors=[abs(ef+sign*u+es*np.hypot(m,k+qs*q)) for sign in (-1,1) for es in (-1,1) for qs in (-1,1)]
 assert min(errors)<2e-15
 lower=(-u+q*np.sqrt(1+4*m*m/(q*q-u*u)))/2
 np.testing.assert_allclose(lower,ef-u,rtol=2e-15)
 np.testing.assert_allclose(jax.jit(g.interfaces)(.034,1.6,mi,mf,k,m).cuts,result.cuts,rtol=3e-15)


def test_implicit_interface_partials_match_unsquared_equation():
 x=jnp.array([.939565413,.938272081,.26,.938918747])
 fn=lambda x:g.interfaces(.034,1.6,*x).cuts[-1]
 u=fn(x);ad=jax.jacrev(fn)(x)
 def residual(x,u):
  mi,mf,k,m=x;ef=jnp.sqrt(m*m+k*k);q=jnp.sqrt(u*u+2*mi*u+mi*mi-mf*mf)
  return ef-u-jnp.sqrt(m*m+(k-q)**2)
 expected=-jax.jacrev(residual,argnums=0)(x,u)/jax.grad(residual,argnums=1)(x,u)
 np.testing.assert_allclose(ad,expected,rtol=2e-13,atol=3e-15)
 for i in range(4):
  h=1e-6;d=np.zeros(4);d[i]=h
  np.testing.assert_allclose(ad[i],(fn(x+d)-fn(x-d))/(2*h),rtol=2e-7,atol=2e-10)


def test_inactive_cuts_share_lower_tangent_and_linear_root_limit():
 fn=lambda low:g.interfaces(low,2.,.939565413,.938272081,.26,.938918747).cuts
 value,derivative=jax.jvp(fn,(jnp.asarray(.1),),(jnp.asarray(1.),))
 np.testing.assert_array_equal(value,np.full(4,.1));np.testing.assert_array_equal(derivative,np.ones(4))
 coefficients=jnp.array([0.,2.,-6.]);roots,ad=jax.jvp(g._roots,(coefficients,),(jnp.array([1.,0.,0.]),))
 assert roots[0]==3.;assert ad[0]==-4.5
 assert not g.interfaces(.1,2.,.94,.939,jnp.inf,.9395).valid


def test_exact_interface_endpoint_is_flagged_and_not_frozen_cut():
 x=(.939565413,.938272081,.26,.938918747)
 root=g.interfaces(.0,2.,*x).cuts[-1]
 result=g.interfaces(root,2.,*x)
 assert result.boundary and not np.any(result.active)
 np.testing.assert_array_equal(result.cuts,jnp.full(4,root))
