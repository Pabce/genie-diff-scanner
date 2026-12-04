import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import mec_empirical_reweight as m
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

P = {'EmpiricalMEC-Mq2d': .4, 'EmpiricalMEC-Mass': 2.15,
     'EmpiricalMEC-Width': .05, 'NSV-Q3Max': 1.2}
OPTIONS = dict(cluster_mass=1.877837494, recoil_mass=1.876544162,
               final_mass=.1056583745, current='CC')


def test_native_rectangle_has_branch_jump_and_is_not_a_q3_cut():
    below = m.rectangle(1.199, .1, 1.2)
    at = m.rectangle(1.2, .1, 1.2)
    assert below[2] == -1. and at[2] == 0.
    lo, hi, cmin, _ = m.rectangle(3., .1, 1.2)
    momentum = np.sqrt(float(hi*hi)-.1**2)
    q3 = np.sqrt(9.+momentum**2-6.*momentum*float(cmin))
    assert q3 > 1.2  # Rectangle includes momenta beyond the naming parameter.


def test_constructed_nodes_map_inside_native_rectangle_and_measure():
    rule = gauss_legendre(8)
    nodes = jax.jit(lambda p: m.quadrature_nodes(p, 3., rule, rule, **OPTIONS))(P)
    active = np.asarray(nodes.weights) > 0
    w, q = np.asarray(nodes.w)[active], np.asarray(nodes.q2)[active]
    mass, ml = OPTIONS['cluster_mass'], OPTIONS['final_mass']
    el = 3.-(w*w-mass*mass+q)/(2*mass)
    pl = np.sqrt(el*el-ml*ml)
    cosine = (6.*el-ml*ml-q)/(6.*pl)
    low, high, cmin, _ = m.rectangle(3., ml, P['NSV-Q3Max'])
    assert nodes.valid and nodes.supported
    assert np.all(el >= float(low)-1e-13) and np.all(el <= float(high)+1e-13)
    assert np.all(cosine >= float(cmin)-1e-13) and np.all(cosine <= 1.+1e-13)
    assert np.all(np.asarray(nodes.weights) >= 0)


def test_invalid_controls_are_not_hidden_by_below_threshold_zero():
    rule = gauss_legendre(4)
    fn = jax.jit(lambda p, e: m.integral(p, e, rule, rule, **OPTIONS))
    bad = fn({**P, 'NSV-Q3Max': jnp.nan}, .01)
    assert bad.value_status == Status.INVALID_INPUT and np.isnan(bad.value)
    zero = fn(P, .01)
    assert zero.value_status == Status.PHYSICAL_ZERO and zero.value == 0.
    assert jax.grad(lambda e: fn(P, e).value)(.01) == 0.


def test_unsupported_em_and_extra_controls_reject_before_support_mask():
    rule = gauss_legendre(4)
    with pytest.raises(NotImplementedError):
        m.integral(P, .01, rule, rule, **{**OPTIONS, 'current': 'EM'})
    with pytest.raises(ValueError):
        m.integral({**P, 'EmpiricalMEC-APower': .9}, .01, rule, rule, **OPTIONS)


def test_q3max_is_inactive_below_native_domain_switch():
    rule = gauss_legendre(8)
    fn = jax.jit(lambda q: m.integral({**P, 'NSV-Q3Max': q}, 1., rule, rule, **OPTIONS).value)
    assert fn(1.2) > 0
    assert jax.grad(fn)(1.2) == 0.



def test_redundant_shape_cut_at_q2_floor_preserves_derivative():
    rule=gauss_legendre(12)
    options={**OPTIONS,'current':'NC','final_mass':0.,'recoil_mass':OPTIONS['cluster_mass']}
    fn=jax.jit(lambda mq:m.integral({**P,'NSV-Q3Max':2.,'EmpiricalMEC-Mq2d':mq},3.,rule,rule,**options).value)
    ad=jax.grad(fn)(.001);h=5e-9;fd=(fn(.001+h)-fn(.001-h))/(2*h)
    assert abs(ad-fd)*.001/abs(fn(.001))<1e-7


def test_duplicate_artificial_edges_cancel_continuous_boundary_terms():
    rule=gauss_legendre(3)
    def integral(cut):
        edges=m._ordered_edges(jnp.array([.1,.9,.4,cut]))
        widths=jnp.diff(edges);x=edges[:-1,None]+widths[:,None]*rule.nodes
        weights=widths[:,None]*rule.weights
        return jnp.sum(jnp.where(weights!=0,weights*x*x,0.))
    fn=jax.jit(integral)
    np.testing.assert_allclose(fn(.4),(.9**3-.1**3)/3,rtol=1e-14)
    assert abs(jax.grad(fn)(.4))<1e-14


def test_near_angular_root_artificial_cut_is_numerically_unqualified_for_ad():
    rule=gauss_legendre(12)
    options=dict(cluster_mass=1.8778,recoil_mass=1.8766,final_mass=.1056583745,current='CC')
    params={**P,'EmpiricalMEC-Mq2d':1.1983816678050607}
    fn=lambda p:m.integral(p,3.,rule,rule,**options)
    for result in (fn(params),jax.jit(fn)(params)):
        assert result.value_status==Status.OK and np.isfinite(result.value)
        assert result.gradient_status==Status.UNQUALIFIED


def test_physical_boundary_status_precedes_numerical_ad_exclusion(monkeypatch):
    rule=gauss_legendre(2)
    nodes=m.Nodes(jnp.array([2.15]),jnp.array([.1]),jnp.array([1.]),True,True,True,True)
    monkeypatch.setattr(m,'quadrature_nodes',lambda *args,**kwargs:nodes)
    result=m.integral(P,3.,rule,rule,**OPTIONS)
    assert result.value_status==Status.OK
    assert result.gradient_status==Status.UNDEFINED_DERIVATIVE
