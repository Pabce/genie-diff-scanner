import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_smith_moniz as sm
from genie_diff_scanner.models import nuclear_smith_moniz_threshold as t

C12 = np.array([.939565413, .938272081, 11.1748631, .1056583745, .221, .02, 10.2540193])
PB = np.array([.939565413, .938272081, 193.6871218, .1056583745, .248, .031, 192.7549242])
def evaluate(x):return t.threshold(sm.Medium(*x[:6]), x[6])


def test_analytic_nuclear_and_bound_thresholds():
    r=evaluate(C12)
    assert r.valid and r.branch==0 and not r.tie
    expected=((C12[6]+C12[1]+C12[3])**2-C12[2]**2)/(2*C12[2])
    np.testing.assert_allclose(r.value,expected,rtol=2e-13)
    tau=C12.copy();tau[3]=1.77686;r=evaluate(tau)
    assert r.valid and r.branch==1 and not r.tie
    u=np.sqrt(tau[0]**2+tau[4]**2)-tau[5]
    expected=((tau[1]+tau[3])**2-(u*u-tau[4]**2))/(2*(u+tau[4]))
    np.testing.assert_allclose(r.value,expected,rtol=2e-13)


def test_corrected_threshold_brackets_overlap_and_native_equation_root():
    r=jax.jit(evaluate)(PB)
    assert r.valid and r.branch==2 and not r.tie
    # Independent SciPy scalar convex-root diagnostic, not native DMINFC.
    np.testing.assert_allclose(r.value,.11212508741258874,rtol=3e-12)
    before=t._minimum_gap(jnp.asarray(PB),r.value-1e-7)
    after=t._minimum_gap(jnp.asarray(PB),r.value+1e-7)
    assert before>0 and after<0
    q,branch=t._minimum_location(jnp.asarray(PB),r.value)
    assert branch==1
    np.testing.assert_allclose(t._gap(PB,r.value,q),0,atol=3e-14)


def test_analytic_gradient_and_corrected_jvp_vjp():
    derivative=jax.jacfwd(lambda x:evaluate(x).value)(jnp.asarray(C12))
    # In the nuclear branch only target, final, residual and lepton masses act.
    np.testing.assert_array_equal(np.asarray(derivative)[[0,4,5]],0)
    factor=(C12[6]+C12[1]+C12[3])/C12[2]
    np.testing.assert_allclose(np.asarray(derivative)[[1,3,6]],factor,rtol=3e-14)
    direction=jnp.array([.1,-.2,.3,-.1,.15,.05,-.2])
    fn=lambda x:evaluate(x).value
    _,jvp=jax.jvp(fn,(jnp.asarray(PB),),(direction,))
    gradient=jax.grad(fn)(jnp.asarray(PB))
    assert jnp.all(jnp.isfinite(gradient))
    np.testing.assert_allclose(jvp,jnp.dot(gradient,direction),rtol=3e-12)


def test_equal_inactive_starting_bounds_do_not_flag_corrected_helium_tau_opening():
    def opening(pair):
        medium = sm.Medium(.939565413, .938272081, 3.7273793, 1.77686, *pair)
        return t.threshold(medium, 2.8083915)

    pair = jnp.array([.4269127651060424, .0022132243882313496])
    value = jax.jit(opening)(pair)
    assert value.valid and value.branch == 2 and not value.tie
    np.testing.assert_allclose(value.value, 2.2681542098381895, rtol=1e-13)
    # Displacing either medium input exchanges the analytic lower bounds.
    # The physical threshold follows the same higher root on both sides.
    gradient = jax.jit(jax.grad(lambda x: opening(x).value))(pair)
    evaluate = jax.jit(lambda x: opening(x).value)
    for i, axis in enumerate(jnp.eye(2)):
        step = 3e-6 * axis
        fd = (evaluate(pair+step) - evaluate(pair-step)) / 6e-6
        np.testing.assert_allclose(gradient[i], fd, rtol=2e-7)


def test_invalid_conditioning_is_not_physical_zero():
    for index,value in [(0,jnp.nan),(4,0.),(5,1e2),(6,0.),(2,-1.)]:
        x=C12.copy();x[index]=value;r=evaluate(x)
        assert not r.valid and jnp.isnan(r.value)


def test_batched_jit_reverse_preserves_all_threshold_branches():
    tau=C12.copy();tau[3]=1.77686
    points=jnp.asarray(np.stack((C12,tau,PB)))
    single=lambda x:evaluate(x).value
    fn=jax.vmap(single)
    coefficients=jnp.asarray([.3,-.2,.7])
    forward=jax.jit(jax.vmap(jax.jacfwd(single)))(points)
    reverse=jax.jit(jax.grad(lambda x:jnp.dot(fn(x),coefficients)))(points)
    np.testing.assert_allclose(reverse,forward*coefficients[:,None],rtol=3e-12,atol=1e-12)


def test_native_exothermic_negative_start_yields_zero_threshold_and_live_upper_Q2():
    from genie_diff_scanner.models import nuclear_smith_moniz_q2
    x = jnp.asarray([.939565413,.938272081,3.7500865,.0005109989461,
                     .055,-.001630013511556844,2.8089211])
    value = evaluate(x)
    assert value.valid and value.value == 0.
    grad = jax.jacfwd(lambda y:evaluate(y).value)(x)
    np.testing.assert_array_equal(grad, 0.)
    bounds = nuclear_smith_moniz_q2.q2_bounds(sm.Medium(*x[:6]),x[6],.5)
    assert bounds.valid and bounds.low==0. and not bounds.tie
    np.testing.assert_allclose(bounds.high,.53146554290024983,rtol=2e-13)



def test_positive_near_zero_threshold_accepts_negative_unclipped_opening_q2():
    x=jnp.asarray([.939565413,.938272081,6.569083,.0005109989461,
                   .055,-.0062482044932093556,5.6303293])
    result=jax.jit(evaluate)(x)
    assert result.valid and result.branch==0 and not result.tie
    np.testing.assert_allclose(result.value,2.9380011799996744e-05,rtol=3e-11)
    q0,_=t._cm(x,result.value)
    assert -x[3]**2<q0<0.
    from genie_diff_scanner.models import nuclear_smith_moniz_q2
    bounds=nuclear_smith_moniz_q2.q2_bounds(sm.Medium(*x[:6]),x[6],result.value+1e-9)
    assert bounds.valid and bounds.empty and bounds.low==0.
    np.testing.assert_allclose(bounds.high,-2.3103326417410416e-7,rtol=2e-7)
