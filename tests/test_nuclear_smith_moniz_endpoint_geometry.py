import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Polynomial as P
from genie_diff_scanner.models import nuclear_smith_moniz_endpoint_geometry as g
X=np.array([.939565413,.938272081,11.1748631,.1056583745,.221,.025,10.2540193,8.])
LO=1e-5;HI=20.


def independent_occupancy(x,kind):
    mi,mf,mt,ml,kf,er,mr,e=x;ef=np.hypot(mi,kf);kk=(ef-er)**2-mf*mf;d=ef*ef-kk
    if kk<=0:return np.array([])
    q=P([0,1]);c=(kf*kf-kk-q)/2
    if kind<2:n=(q+(mr+mf)**2-mt*mt)/(2*mt);v=P([1])
    else:n=4*e*e*q-(q+ml*ml)**2;v=4*e*(q+ml*ml)
    roots=((c*v-ef*n)**2-kk*(n*n+q*v*v)).roots();accepted=[]
    for r in roots:
        if abs(r.imag)>1e-8 or not LO<r.real<HI:continue
        r=r.real;nu=n(r)/v(r);cc=c(r);sign=1 if kind in (1,3) else -1
        actual=(ef*cc+sign*np.sqrt(kk*(cc*cc+d*r)))/d
        if 0<=nu<=ef-mi and r+2*nu*er-er*er>0 and abs(nu-actual)<1e-9:accepted.append(r)
    return np.sort(accepted)


def test_complete_occupancy_roots_against_independent_polynomials():
    fn=jax.jit(lambda x:g.endpoint_switches(x[:6],x[6],x[7],LO,HI))
    for ml,e,er in ((.105658,.8,.025),(.105658,8.,.025),(1.77686,8.,.025),(.105658,8.,.01),(.105658,8.,.08)):
        x=X.copy();x[3]=ml;x[7]=e;x[5]=er;out=fn(x);assert out.valid
        for kind,(a,b) in enumerate(((0,1),(1,3),(3,5),(5,9))):
            actual=np.sort(np.asarray(out.cuts[a:b])[np.asarray(out.active[a:b])])
            np.testing.assert_allclose(actual,independent_occupancy(x,kind),rtol=2e-9,atol=3e-13)


def test_line_roots_and_all_input_partials():
    fn=lambda x:g.endpoint_switches(x[:6],x[6],x[7],LO,HI).cuts
    x=jnp.asarray(X);out=g.endpoint_switches(x[:6],x[6],x[7],LO,HI);assert out.valid and not out.tie
    active=np.asarray(out.active);jac=np.asarray(jax.jit(jax.jacfwd(fn))(x));assert np.isfinite(jac).all()
    for h in (1e-6,3e-7):
        columns=[]
        for i in range(8):
            delta=np.zeros(8);delta[i]=h*max(abs(X[i]),.01)
            columns.append((np.asarray(fn(x+delta))-np.asarray(fn(x-delta)))/(2*delta[i]))
        np.testing.assert_allclose(jac[active],np.stack(columns,axis=1)[active],rtol=3e-5,atol=2e-7)
    direction=jnp.linspace(-.3,.6,8);covector=jnp.linspace(.1,.8,16)
    _,jvp=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x)
    np.testing.assert_allclose(jvp,jac@direction,rtol=3e-12,atol=3e-12)
    np.testing.assert_allclose(pull(covector)[0],covector@jac,rtol=3e-12,atol=3e-12)
    mi,mf,mt,ml,kf,er,mr,e=X;ef=np.hypot(mi,kf);floor=ef-mi
    for i in np.flatnonzero(active[9:])+9:
        q=float(out.cuts[i]);nu0=(q+mf*mf-(mi-er)**2)/(2*(mi-er));nuclear=((mr+mf)**2+q-mt*mt)/(2*mt);lepton=e*q/(q+ml*ml)-(q+ml*ml)/(4*e)
        left=nu0 if i<13 else floor;right=nuclear if i in (9,13) else floor if i==12 else lepton
        np.testing.assert_allclose(left,right,rtol=3e-10,atol=3e-12)


def test_invalid_and_inactive_cut_tangents():
    bad=g.endpoint_switches(X[:6],X[6],np.inf,LO,HI)
    assert not bad.valid and np.isnan(bad.cuts).all()
    fn=lambda lo:g.endpoint_switches(X[:6],X[6],X[7],lo,.5).cuts
    out=g.endpoint_switches(X[:6],X[6],X[7],.3,.5)
    assert out.valid and not np.asarray(out.active).any()
    np.testing.assert_array_equal(jax.jacfwd(fn)(.3),np.ones(16))
