"""Independent regular-support geometry; not native numerical qualification."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize_scalar,brentq
from genie_diff_scanner.models.nuclear_smith_moniz import Medium
from genie_diff_scanner.models import nuclear_smith_moniz_q2 as m


def independent(x):
 mi,mf,mt,ml,kf,er,mr,e=map(float,x);u=np.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf
 s=2*e*mt+mt*mt;en=(s-mt*mt)/(2*np.sqrt(s));el=(s+ml*ml-(mr+mf)**2)/(2*np.sqrt(s));pl=np.sqrt(el*el-ml*ml)
 lo,hi=2*en*(el-pl)-ml*ml,2*en*(el+pl)-ml*ml
 def surfaces(q):
  a=(q+mf*mf-b)/2;ss=np.sqrt(a*a+q*b)
  return ((mr+mf)**2+q-mt*mt)/(2*mt),(a*u-kf*ss)/b,e*q/(q+ml*ml)-(q+ml*ml)/(4*e),(a*u+kf*ss)/b
 f=lambda q:surfaces(q)[1]-surfaces(q)[2];g=lambda q:surfaces(q)[0]-surfaces(q)[3]
 opt=minimize_scalar(f,bounds=(lo,hi),method='bounded',options={'xatol':1e-14});qstar=min((lo,opt.x,hi),key=f)
 assert f(qstar)<0
 low=brentq(f,lo,qstar,xtol=1e-14) if f(lo)>0 else lo
 high=brentq(f,qstar,hi,xtol=1e-14) if f(hi)>0 else hi
 if g(low)>0:low=high if g(high)>0 else brentq(g,low,high,xtol=1e-14)
 return np.array([max(low,0),high]),surfaces


def result(x):
 r=m.q2_bounds(Medium(*x[:6]),x[6],x[7]);return jnp.stack((r.low,r.high))


def test_independent_regular_overlap_and_unsquared_constraints():
 for ml,e in ((.000511,.8),(.105,.8),(1.776,8.)):
  x=np.array([.94,.939,11.17,ml,.22,.025,10.25,e]);expected,surfaces=independent(x)
  actual=m.q2_bounds(Medium(*x[:6]),x[6],x[7]);assert actual.valid and not actual.empty and not actual.tie
  np.testing.assert_allclose([actual.low,actual.high],expected,rtol=2e-11,atol=3e-14)
  for q in np.linspace(float(actual.low),float(actual.high),51):
   a,b,c,d=surfaces(q);assert max(a,b)<=min(c,d)+3e-13


def test_implicit_derivatives_all_eight_inputs_and_jvp_vjp():
 x=jnp.array([.94,.939,11.17,.105,.22,.025,10.25,.8]);fn=jax.jit(result);jac=np.asarray(jax.jit(jax.jacfwd(result))(x));assert np.isfinite(jac).all()
 for i in range(8):
  h=2e-6*max(abs(float(x[i])),.01);v=np.eye(8)[i]*h
  fd=(np.asarray(fn(x+v))-np.asarray(fn(x-v)))/(2*h)
  np.testing.assert_allclose(jac[:,i],fd,rtol=3e-6,atol=1e-8)
 direction=jnp.linspace(.001,.008,8);v,t=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x);cot=jnp.array([.3,-.2])
 np.testing.assert_allclose(jnp.dot(t,cot),jnp.dot(direction,pull(cot)[0]),rtol=2e-12,atol=2e-12)


def test_invalid_and_below_nuclear_threshold_are_not_physical_zero():
 x=np.array([.94,.939,11.17,.105,.22,.025,10.25,.8])
 for i,value in ((4,0.),(5,2.),(7,.001),(2,np.inf)):
  y=x.copy();y[i]=value;r=m.q2_bounds(Medium(*y[:6]),y[6],y[7]);assert not r.valid and not r.empty and np.isnan(r.low)


def test_bisection_keeps_exact_tangent_endpoint_roots():
    fn=lambda x,q:(q-x)**2
    for low,high,root in ((1.,3.,1.),(-1.,2.,2.)):
        assert float(m._bisect(fn,jnp.asarray(root),jnp.asarray(low),jnp.asarray(high)))==root
