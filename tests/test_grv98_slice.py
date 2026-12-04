"""Exact slice parity at native knots, clamps, diagonals and live BY inputs."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets import grv98,grv98_slice
from genie_diff_scanner.models import dis_em,dis_slice,dis_join
from genie_diff_scanner.observables import c12,inelastic_c12 as f,angular_c12 as angular
from genie_diff_scanner.inference.fit_spec import FitSpec
from test_res_dis import grid


def varied_grid():
    g=grid();a=np.random.default_rng(41).uniform(.3,4.,g.coefficients.shape)
    return g._replace(coefficients=jnp.asarray(a))


def test_slice_native_q_clamps_knots_and_triangle_derivatives():
    g=varied_grid();qs=[.3,.8,.80001,.91,1.,1.+1e-12,1.7,3.,4.]
    samples=[]
    for q in qs:
        crossing=np.asarray(grv98.diagonal_crossings(g,q))
        xs=np.r_[.0001,np.asarray(g.x),1.2,crossing*(1-1e-12),crossing,crossing*(1+1e-12)]
        samples.extend((x,q) for x in xs)
    def compare(v):
        x,q=v
        return jnp.stack([grv98.evaluate(g,x,q),grv98_slice.evaluate(grv98_slice.prepare(g,q),x)])
    values=jax.jit(jax.vmap(compare))(jnp.asarray(samples))
    derivatives=jax.jit(jax.vmap(jax.jacrev(compare)))(jnp.asarray(samples))
    np.testing.assert_allclose(values[:,0],values[:,1],rtol=3e-13,atol=3e-14)
    np.testing.assert_allclose(derivatives[:,0],derivatives[:,1],rtol=3e-12,atol=1e-10)


@pytest.mark.parametrize('neutron',[False,True])
def test_sliced_structure_all36_and_live_floor_derivatives(neutron):
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));g=varied_grid()
    z=jnp.linspace(-.04,.04,36);floor=[cc.name for cc in bound.controls].index('PDF-Q2min')
    # Exercise both sides and the tie of the model floor as well as its native
    # hard jump. The unchecked derivatives must match, even at nonsmooth knots.
    def compare(v,q):
        p=bound.unpack(v).inelastic
        sliced=grv98_slice.prepare(g,jnp.maximum(q,p.dis.pdf_q2_min))
        old=jnp.asarray(dis_em.structure_functions(g,p.dis,p.common,.27,q,neutron))
        new=jnp.asarray(dis_slice.structure_functions_sliced(sliced,p.dis,p.common,.27,q,neutron))
        return jnp.stack([old,new])
    for q,pdf in ((.37,.80001),(.37,.8),(.37,.8+1e-10),(1.2,.9),(1.2,1.2),(1.2,1.4)):
        zz=z.at[floor].set((pdf-bound.centers[floor])/bound.spec.free[floor].scale)
        val=jax.jit(compare)(zz,q);jac=jax.jit(jax.jacrev(compare,argnums=(0,1)))(zz,q)
        np.testing.assert_allclose(val[0],val[1],rtol=3e-13,atol=1e-13)
        for leaf in jac:np.testing.assert_allclose(leaf[0],leaf[1],rtol=5e-12,atol=3e-11)


@pytest.mark.parametrize('neutron',[False,True])
def test_sliced_dis_node_all36_and_moving_p_w_derivatives(neutron):
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));g=varied_grid()
    point=jnp.array([1.5,.8,.7933533402912352]);rule=f.rules(2,2,4,64)
    def compare(v):
        p=bound.unpack(v[:36]).inelastic;pn,w=v[-2:]
        geom=angular.geometry(p,point,pn,w,neutron,True)
        x=jnp.clip(geom.q2/(w*w-geom.mass*geom.mass+geom.q2),0.,1.)
        sliced=grv98_slice.prepare(g,jnp.maximum(geom.q2,p.dis.pdf_q2_min))
        sf=dis_slice.structure_functions_sliced(sliced,p.dis,p.common,x,geom.q2,neutron)
        join=dis_join.build(p.dis,p.common,neutron)
        return jnp.stack([angular.dis_node(g,p,point,pn,w,neutron,rule,join,certified=True),
                          angular.dis_node_from_structure(p,point,pn,w,neutron,rule,join,sf,certified=True)])
    vector=jnp.r_[jnp.linspace(-.03,.03,36),.18,1.25]
    val=jax.jit(compare)(vector);jac=jax.jit(jax.jacrev(compare))(vector)
    np.testing.assert_allclose(val[0],val[1],rtol=3e-13,atol=1e-10)
    np.testing.assert_allclose(jac[0],jac[1],rtol=3e-10,atol=2e-8)


def test_sparse_slice_hook_preserves_parameter_node_and_shared_adjoints():
    from genie_diff_scanner.observables.sparse_c12 import SparseFold
    from genie_diff_scanner.observables.shared_c12 import SharedParameters
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    rule=f.rules(2,2,4,64);model=c12.Model(None,None,varied_grid())
    factory=SharedParameters(bound,rule.normalization)
    original=SparseFold(model,bound,rule,component='dis',shared_factory=factory,pdf_mode='native')
    sliced=SparseFold(model,bound,rule,component='dis',shared_factory=factory,pdf_mode='slice')
    z=jnp.linspace(-.03,.03,36);point=jnp.array([1.5,.8,.7933533402912352])
    nodes=jnp.array([[.17,.19],[1.22,1.3],[.03,.04]]);shared=factory.prepare(z,True)
    a=original.kernel_vg(z,nodes,point,False,shared.values)
    b=sliced.kernel_vg(z,nodes,point,False,shared.values)
    for aa,bb in zip(jax.tree.leaves(a),jax.tree.leaves(b)):
        np.testing.assert_allclose(aa,bb,rtol=3e-10,atol=2e-8)
