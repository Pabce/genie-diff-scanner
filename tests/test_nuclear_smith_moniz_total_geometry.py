import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Polynomial as Polynomial
from genie_diff_scanner.models import nuclear_smith_moniz_total_geometry as g

BASE=np.array([.939565413,.938272081,11.1748631,.1056583745,.221,.025,10.2540193,8.])
LOW=1e-5;HIGH=20.


def independent_roots(x,kind):
    mi,mf,mt,ml,kf,er,mr,e=x;u=np.sqrt(mi*mi+kf*kf)-er;b=u*u-kf*kf
    q=Polynomial([0.,1.]);a=(q+mf*mf-b)/2
    if kind=='low':n=(q+(mr+mf)**2-mt*mt)/(2*mt);d=Polynomial([1.])
    else:n=4*e*e*q-(q+ml*ml)**2;d=4*e*(q+ml*ml)
    # Independent polynomial roots, with original unsquared branch selection.
    roots=((u*n-a*d)**2-kf*kf*(n*n+q*d*d)).roots();accepted=[]
    for root in roots:
        if abs(root.imag)>1e-9 or not LOW<root.real<HIGH:continue
        r=root.real;aa=(r+mf*mf-b)/2;ss=np.sqrt(aa*aa+b*r)
        nu=(aa*u+(-1 if kind=='low' else 1)*kf*ss)/b
        if abs(nu-n(r)/d(r))<1e-8:accepted.append(r)
    return np.sort(accepted)


def test_all_roots_match_independent_polynomial_and_eager_jit():
    compiled=jax.jit(lambda x:g.outer_switches(x[:6],x[6],x[7],LOW,HIGH))
    for ml,e in ((.000511,.8),(.105658,.8),(.105658,8.),(1.77686,.8),(1.77686,8.)):
        x=BASE.copy();x[3]=ml;x[7]=e
        for fn in (lambda z:g.outer_switches(z[:6],z[6],z[7],LOW,HIGH),compiled):
            out=fn(jnp.array(x));assert out.valid and not out.tie
            for sl,kind in ((slice(0,2),'low'),(slice(2,6),'high')):
                actual=np.sort(np.asarray(out.cuts[sl])[np.asarray(out.active[sl])])
                np.testing.assert_allclose(actual,independent_roots(x,kind),rtol=3e-10,atol=3e-13)


def test_implicit_all_input_partials_and_jvp_vjp():
    fn=lambda x:g.outer_switches(x[:6],x[6],x[7],LOW,HIGH).cuts
    x=jnp.asarray(BASE);out=g.outer_switches(x[:6],x[6],x[7],LOW,HIGH);active=np.asarray(out.active)
    jac=np.asarray(jax.jit(jax.jacfwd(fn))(x));assert np.all(np.isfinite(jac))
    for h in (1e-5,3e-6):
        columns=[]
        for i in range(8):
            delta=np.zeros(8);delta[i]=h*max(abs(BASE[i]),.1)
            # Finite differences use independent polynomial roots, not this
            # bisection or its AD rule. Match lower/upper sorted root labels.
            p=np.r_[independent_roots(BASE+delta,'low'),independent_roots(BASE+delta,'high')]
            m=np.r_[independent_roots(BASE-delta,'low'),independent_roots(BASE-delta,'high')]
            columns.append((p-m)/(2*delta[i]))
        fd=np.stack(columns,axis=1)
        np.testing.assert_allclose(jac[active],fd,rtol=4e-5,atol=2e-7)
    direction=jnp.linspace(-.4,.7,8);covector=jnp.arange(1.,7.)
    _,jvp=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x)
    np.testing.assert_allclose(jvp,jac@direction,rtol=2e-12,atol=2e-12)
    np.testing.assert_allclose(pull(covector)[0],covector@jac,rtol=2e-12,atol=2e-12)


def test_invalid_and_inactive_boundaries_stay_distinct():
    bad=g.outer_switches(BASE[:6],BASE[6],np.inf,LOW,HIGH)
    assert not bad.valid and np.isnan(bad.cuts).all() and not np.asarray(bad.active).any()
    x=jnp.asarray(BASE);out=g.outer_switches(x[:6],x[6],x[7],.3,.5)
    assert out.valid and not np.asarray(out.active).any()
    np.testing.assert_array_equal(out.cuts,np.full(6,.3))
    jac=jax.jacfwd(lambda a:g.outer_switches(x[:6],x[6],x[7],a,.5).cuts)(.3)
    np.testing.assert_array_equal(jac,np.ones(6))
