"""The live sparse fold must retain explicit and moving-node derivatives."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.observables import c12,inelastic_c12 as f,prepared_c12 as dense
from genie_diff_scanner.observables.sparse_c12 import dis_node,SparseFold
from genie_diff_scanner.models import dis_join,res_em
from genie_diff_scanner.observables.shared_c12 import SharedParameters
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.parameters.g21 import CONTROLS
from test_res_dis import grid


def test_spec_selects_every_supported_xml_control():
    spec=FitSpec.from_dict(json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text()))
    assert {c.name for c in spec.free}=={c.name for c in CONTROLS}
    assert len(spec.free)==36 and all(c.prior_sigma is None for c in spec.free)


def test_dis_only_kernel_preserves_full_parameter_jacobian():
    spec=FitSpec.from_dict(json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text()))
    bound=spec.bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));g=grid();rule=f.rules(2,4,4,64)
    point=jnp.array([1.5,.9,.8]);pn=.18;w=1.25
    def compare(z):
        p=bound.unpack(z).inelastic;join=dis_join.build(p.dis,p.common,True)
        value=dis_node(g,p,point,pn,w,True,rule,join)
        _,wo,bare,_=dense.node(g,p,*point,pn,w,True,rule,res_em.normalizations(p.res,p.common,rule.normalization))
        reference=bare*p.dis.scale*jnp.where(wo<p.common.wcut,p.dis.nrb_scale*dis_join.evaluate(join,wo),1.)
        return jnp.stack([value,reference])
    z=jnp.linspace(-.03,.03,36).at[20].set(.1)
    values=jax.jit(compare)(z);jac=jax.jit(jax.jacrev(compare))(z)
    np.testing.assert_allclose(values[0],values[1],rtol=2e-13)
    np.testing.assert_allclose(jac[0],jac[1],rtol=2e-11,atol=2e-10)


def test_sparse_fold_physical_zero_before_quadrature():
    spec=FitSpec.from_dict({'free':['Wcut']});bound=spec.bind()
    model=c12.Model(None,None,grid())
    sparse=SparseFold(model,bound,f.rules(2,2,2,16),component='res')
    value,jac,counts=sparse.evaluate(np.zeros(1),[2.222,2.1,.999])
    np.testing.assert_array_equal(value,0.);np.testing.assert_array_equal(jac,0.)
    assert counts==[]


def test_shared_quantities_reject_stale_or_value_only_snapshot():
    bound=FitSpec.from_dict({'free':['Wcut','RES-Mv']}).bind()
    rule=f.rules(2,2,2,16);factory=SharedParameters(bound,rule.normalization)
    sparse=SparseFold(c12.Model(None,None,grid()),bound,rule,component='res',shared_factory=factory)
    z=np.zeros(2);shared=factory.prepare(z,False)
    with pytest.raises(ValueError,match='current parameters'):
        sparse.evaluate(z,[1.5,.9,.8],True,shared=shared)
    with pytest.raises(ValueError,match='current parameters'):
        sparse.evaluate(z+np.array([.01,0]),[1.5,.9,.8],False,shared=shared)


@pytest.mark.parametrize('component',['res','dis'])
def test_shared_chain_rule_includes_moving_knots_and_normalizations(component):
    # Exercise the hoisted derivative contract against a single end-to-end AD
    # graph. The numerical/native join and RES normalization both vary.
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    rule=f.rules(2,2,2,64);factory=SharedParameters(bound,rule.normalization)
    sparse=SparseFold(c12.Model(None,None,grid()),bound,rule,component=component,shared_factory=factory)
    z=jnp.zeros(36);nodes=jnp.array([[.17,.19],[1.22,1.3],[.03,.04]]);point=jnp.array([1.5,.9,.8])
    shared=factory.prepare(z,True)
    value,(direct,_,cot)=sparse.kernel_vg(z,nodes,point,False,shared.values)
    chained=np.asarray(direct).copy()
    for leaf,jac in zip(jax.tree.leaves(cot),shared.jacobian):chained+=np.asarray(leaf).ravel()@jac.reshape((-1,36))
    reference=jax.jit(jax.value_and_grad(lambda zz:sparse.kernel(zz,nodes,point,False,factory.value(zz))))(z)
    np.testing.assert_allclose(value,reference[0],rtol=2e-13)
    np.testing.assert_allclose(chained,reference[1],rtol=2e-10,atol=1e-10)


def test_geometry_reverse_contraction_matches_all_forward_columns():
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    sparse=SparseFold(c12.Model(None,None,grid()),bound,f.rules(2,2,2,32),component='dis')
    z=np.zeros(36);z[0]=(1.3-bound.centers[0])/bound.spec.free[0].scale
    point=jnp.array([1.5,.8,.7933533402912352]);plan=sparse.topology(z,point,False)
    take=np.linspace(0,plan.active_panels-1,8,dtype=int)
    args=(jnp.asarray(z)[sparse.geometry_indices],point,False,plan.momentum_indices,plan.panel_p[take],plan.panel_w[take])
    nodes=sparse.geometry(*args);cot=jnp.asarray(np.random.default_rng(4).normal(size=nodes.shape))
    expected=np.einsum('cn,cng->g',np.asarray(cot),np.asarray(sparse.geometry_jac(*args)))
    np.testing.assert_allclose(sparse.geometry_vjp(*args,cot),expected,rtol=3e-10,atol=1e-10)


@pytest.mark.parametrize('component',['res','dis'])
def test_shared_nuclear_measure_keeps_radius_derivative_at_nontrivial_tail(component):
    bound=FitSpec.from_dict({'free':[{'name':'NUCL-R0','scale':.14}]}).bind()
    sparse=SparseFold(c12.Model(None,None,grid()),bound,f.rules(2,2,2,32),
                      component=component,join_stride=16,chunk=1024)
    z=np.array([(.8-1.4)/.14]);point=np.array([1.5,.8,.7933533402912352])
    value,jac,_=sparse.evaluate(z,point,True)
    step=1e-5
    fd=(sparse.evaluate(z+step,point,False)[0]-sparse.evaluate(z-step,point,False)[0])/(2*step)
    channel=0 if component=='res' else 1
    assert abs(jac[channel,0])>1e-4
    np.testing.assert_allclose(jac[:,0],fd,rtol=1e-7,atol=2e-8)


@pytest.mark.parametrize('component',['res','dis'])
def test_selected_endpoints_match_stable_dense_sort_and_derivatives(component):
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    bound=FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    fold=SparseFold(c12.Model(None,None,grid()),bound,f.rules(2,2,2,32),component=component,join_stride=8)
    z=jnp.linspace(-.02,.02,36);point=jnp.array([1.5,.8,.7933533402912352]);g=z[fold.geometry_indices]
    plan=fold.topology(z,point,False)
    edges,order=fold.ordered_edges(g,point,False,plan.momentum_indices)
    # Include every active panel and padded coincident endpoints. The ranks
    # are the independent stable-sort reference, not another endpoint formula.
    inverse=np.argsort(np.asarray(order),axis=1)
    ranks=jnp.asarray(inverse[np.asarray(plan.panel_p),np.asarray(plan.panel_w)[:,0]])
    args=(g,point,False,plan.momentum_indices,plan.panel_p)
    selected=fold.geometry(*args,plan.panel_w);dense=fold.geometry(*args,ranks)
    np.testing.assert_allclose(selected,dense,rtol=2e-13,atol=1e-14)
    cot=jnp.asarray(np.random.default_rng(8).normal(size=selected.shape))
    np.testing.assert_allclose(fold.geometry_vjp(*args,plan.panel_w,cot),
                               fold.geometry_vjp(*args,ranks,cot),rtol=1e-9,atol=1e-9)
