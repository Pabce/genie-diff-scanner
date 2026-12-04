"""Analytic round trips and implicit derivatives of W/PDF panel crossings."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import kno_pdf_crossings as model
from genie_diff_scanner.models.dis_structure import Constants
from genie_diff_scanner.assets.grv98 import Grid


def xi(a,b,m,w,q):
    d=w*w-m*m
    return 2*(q+b)/(d+q+jnp.sqrt((d+q)**2+4*Constants().proton_mass**2*q)+2*a)


def test_forward_round_trips_and_off_shell_mass():
    roots=jax.jit(model.by_roots)
    for m in (.8,.939565413,1.05):
        for w in (1.4,1.405):
            for q in (.15,.4,.75):
                k=xi(.538,.305,m,w,q);r=np.asarray(roots(.538,.305,m,w,k))
                live=r[r>0]
                assert len(live)==1
                np.testing.assert_allclose(live,[q],rtol=5e-14,atol=2e-15)


def test_all_five_implicit_partials_against_inverse_identity():
    # Differentiate the independent forward expression, not the polynomial.
    a,b,m,w,q=.538,.305,.91,1.405,.43;k=float(xi(a,b,m,w,q))
    args=jnp.asarray([a,b,m,w,k])
    live=np.flatnonzero(np.asarray(model.by_roots(*args))>0)[0]
    jac=np.asarray(jax.jacrev(lambda t:model.by_roots(*t)[live])(args))
    forward=np.asarray(jax.grad(lambda t:xi(*t))(jnp.asarray([a,b,m,w,q])))
    expected=np.r_[-forward[:4]/forward[4],1/forward[4]]
    np.testing.assert_allclose(jac,expected,rtol=3e-13,atol=3e-13)
    _,jvp=jax.jvp(lambda t:model.by_roots(*t)[live],(args,),(jnp.arange(1.,6.),))
    np.testing.assert_allclose(jvp,jac@np.arange(1.,6.),rtol=2e-14)


def test_linear_branch_and_extraneous_squared_root():
    np.testing.assert_array_equal(model.by_roots(.538,.305,.939565413,1.4,1.),[-1.,-1.])
    # This deliberately large B gives a genuine k=1 root. Its derivative with
    # respect to k includes the otherwise vanishing quadratic coefficient.
    args=jnp.asarray([.1,2.,.938,1.4,1.]);r=np.asarray(model.by_roots(*args))
    assert r[0]>0 and r[1]==-1.
    np.testing.assert_allclose(xi(*args[:4],r[0]),1.,rtol=1e-14)
    forward=np.asarray(jax.grad(lambda t:xi(*t))(jnp.r_[args[:4],r[0]]))
    jac=jax.jacrev(lambda t:model.by_roots(*t)[0])(args)
    np.testing.assert_allclose(jac,np.r_[-forward[:4]/forward[4],1/forward[4]],rtol=3e-13)
    np.testing.assert_array_equal(model.by_roots(.5,.3,.9,1.4,0.),[-1.,-1.])


def test_qpm_fixed_x_crossing():
    q=model.qpm_roots(.9,jnp.asarray([1.4,1.405]),.3)
    np.testing.assert_allclose(q/(jnp.asarray([1.4,1.405])**2-.9**2+q),.3,rtol=2e-15)
    assert float(model.qpm_roots(.9,1.4,1.))==-1.


def test_frozen_lookup_floor_is_live_and_varying_lookup_gets_no_cuts():
    grid=Grid(jnp.asarray([.2,.3,.5,1.]),jnp.asarray([.8,1.2,2.]),jnp.ones((3,2),dtype=bool),jnp.zeros((4,3,6)))
    p={'structure':{'BY-A':.538,'BY-B':.305,'PDF-Q2min':.91},'pdf':{'PDF-Q2min':.86}}
    fn=lambda floor:model.frozen_q_splits(grid,{**p,'structure':{**p['structure'],'PDF-Q2min':floor}},.938,(1.4,1.405),(.15,.75))
    values=fn(.91);gradient=jax.jacrev(fn)(.91)
    assert bool(jnp.any((values>.15)&(values<.75)))
    assert bool(jnp.any(jnp.abs(gradient)>0))
    varied=model.frozen_q_splits(grid,p,.938,(1.4,1.405),(.15,1.1))
    np.testing.assert_array_equal(varied,np.full(varied.shape,.15))


def test_native_small_downward_jump_does_not_imply_frozen_lookup():
    grid=Grid(jnp.asarray([.2,.3,.5,1.]),jnp.asarray([.8,1.2,2.]),jnp.ones((3,2),dtype=bool),jnp.zeros((4,3,6)))
    p={'structure':{'BY-A':.538,'BY-B':.305,'PDF-Q2min':.7},'pdf':{'PDF-Q2min':.7}}
    values=model.frozen_q_splits(grid,p,.938,(1.4,1.405),(.75,.80001))
    np.testing.assert_array_equal(values,np.full(values.shape,.75))
    # An interval entirely below the native switch really is constant and
    # retains its interior W/PDF intersections.
    below=model.frozen_q_splits(grid,p,.938,(1.4,1.405),(.15,.75))
    assert bool(jnp.any((below>.15)&(below<.75)))
