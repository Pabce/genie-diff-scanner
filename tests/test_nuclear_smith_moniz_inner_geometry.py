import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz_inner_geometry as g
from genie_diff_scanner.models import nuclear_smith_moniz_projection as p

M=np.array([.939565413,.938272081,11.1748631,.1056583745,.221,.025])


def test_roots_satisfy_independent_collinear_momentum_equation():
    fn=jax.jit(lambda q:g.inner_switches(jnp.array(M),q,.001,.06))
    for q in (.001,.005,.01,.02,.03,.1):
        out=fn(q);assert out.valid
        mi,mf,_,_,kf,er=M;ef=np.sqrt(mi*mi+kf*kf);u=ef-er
        for i in (2,3):
            if not out.active[i]:continue
            nu=float(out.cuts[i]);initial=np.sqrt((ef-nu)**2-mi*mi);final=np.sqrt(u*u-mf*mf);transfer=np.sqrt(nu*nu+q)
            cosine=(final*final-initial*initial-transfer*transfer)/(2*initial*transfer)
            np.testing.assert_allclose(abs(cosine),1.,rtol=2e-11,atol=2e-11)
            delta=1e-6
            def gap(v):
                q3=np.sqrt(v*v+q);cf=(v-er)/q3;df=(er*er-2*v*er-q+mi*mi-mf*mf)/(2*q3*mi)
                angular=mi*(cf*df+np.sqrt(1-cf*cf+df*df))/(1-cf*cf)
                return angular-(ef-v)
            assert gap(nu-delta)*gap(nu+delta)<0


def test_zero_momentum_cusp_and_inactive_cut_tangents():
    out=g.inner_switches(jnp.array(M),.1,.01,.2);assert out.valid and out.active[0]
    zero=out.cuts[0];bounds=p.momentum_bounds(M,.1,zero)
    np.testing.assert_allclose(bounds.low,0.,atol=3e-8)
    for v in (zero-1e-4,zero+1e-4):assert p.momentum_bounds(M,.1,v).low>0
    fn=lambda lo:g.inner_switches(jnp.array(M),.1,lo,.06).cuts
    out=g.inner_switches(jnp.array(M),.1,.01,.06)
    mask=np.asarray(~out.active)
    np.testing.assert_array_equal(np.asarray(jax.jacfwd(fn)(.01))[mask],np.ones(mask.sum()))


def test_live_root_derivatives_and_malformed_domain():
    # Occupancy joins depend on mi,mf,kF,binding,Q2; target/lepton inputs
    # deliberately have zero partials in this native momentum geometry.
    x=jnp.r_[jnp.asarray(M),.005]
    fn=lambda x:g.inner_switches(x[:6],x[6],.001,.06).cuts
    out=g.inner_switches(x[:6],x[6],.001,.06);active=np.asarray(out.active)
    jac=np.asarray(jax.jit(jax.jacfwd(fn))(x));assert np.isfinite(jac).all()
    for h in (1e-6,3e-7):
        columns=[]
        for i in range(7):
            step=h*max(abs(float(x[i])),.01);delta=np.zeros(7);delta[i]=step
            columns.append((np.asarray(fn(x+delta))-np.asarray(fn(x-delta)))/(2*step))
        np.testing.assert_allclose(jac[active],np.stack(columns,axis=1)[active],rtol=2e-5,atol=2e-7)
    direction=jnp.arange(7.)/7;covector=jnp.arange(1.,5.)
    _,jvp=jax.jvp(fn,(x,),(direction,));_,pull=jax.vjp(fn,x)
    np.testing.assert_allclose(jvp,jac@direction,rtol=3e-13,atol=3e-13)
    np.testing.assert_allclose(pull(covector)[0],covector@jac,rtol=3e-13,atol=3e-13)
    for bad in (M*np.inf,M.copy()):
        if np.isfinite(bad).all():bad[5]=bad[0]
        result=g.inner_switches(bad,.001,.001,.06)
        assert not result.valid and np.isnan(result.cuts).all()
    unsupported=g.inner_switches(M,.0001,0.,.06)
    assert not unsupported.valid and np.isnan(unsupported.cuts).all()


def test_signed_effective_transfer_splits_beryllium_without_losing_the_fermi_join():
    medium = (.939565413, .938272081, 14.0201278, .0005109989461, .169, .003034299981788968)
    q2, low, high = 3e-8, .001496, .00214
    regular = g.inner_switches(medium, q2, low, high)
    signed = g.inner_switches(medium, q2, low, high, signed_transfer=True)
    er = medium[-1]
    assert not regular.valid and signed.valid
    assert signed.active[4]
    np.testing.assert_allclose(q2 + 2*er*signed.cuts[4], er**2, rtol=2e-15)
    assert np.any(signed.active[2:4])
