"""Fused x-order differentiation and conservative physical-zero pruning."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.observables import c12,inelastic_c12 as f
from genie_diff_scanner.observables.dis_x_c12 import DisXFold,Rules
from genie_diff_scanner.observables.dis_x_fused import FusedDisXFold,Rules as FusedRules
from genie_diff_scanner.observables.sparse_c12 import SparseFold
from genie_diff_scanner.inference.fit_spec import FitSpec
from test_res_dis import grid


def bound():
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    return FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))


@pytest.mark.parametrize('cut,r0',[(1.7,1.4),(1.3,.8)])
@pytest.mark.parametrize('compact',[False,True])
def test_fused_values_all_columns_and_counts_match_staged(cut,r0,compact):
    b=bound();model=c12.Model(None,None,grid());rule=Rules(x=2,momentum=2,phi=2,join_stride=64,histogram_stride=32)
    old=DisXFold(model,b,rule);new=FusedDisXFold(model,b,rule,shared_factory=old.shared_factory,compact_endpoints=compact)
    z=np.zeros(36);z[0]=(cut-1.7)/.17;z[-1]=(r0-1.4)/.14
    pt=np.array([1.5,.8,.7933533402912352]);shared=old.shared_factory.prepare(z,True)
    a,ga,ca=old.evaluate(z,pt,True,shared=shared);v,g,c=new.evaluate(z,pt,True,shared=shared)
    assert c==ca
    np.testing.assert_allclose(v,a,rtol=2e-12,atol=1e-10)
    np.testing.assert_allclose(g,ga,rtol=2e-9,atol=1e-8)


def test_zero_and_snapshot_validation():
    b=bound();fold=FusedDisXFold(c12.Model(None,None,grid()),b);z=np.zeros(36)
    v,g,c=fold.evaluate(z,[2.222,2.1,.999]);assert c==[]
    np.testing.assert_array_equal(v,0);np.testing.assert_array_equal(g,0)
    with pytest.raises(ValueError,match='Invalid'):fold.evaluate(z,[1.,1.1,.9])
    with pytest.raises(ValueError,match='Stale'):fold.evaluate(z,[1.5,.8,.8],True,shared=fold.shared_factory.prepare(z,False))
    with pytest.raises(ValueError):FusedRules(momentum=0)


def test_empty_panel_pruning_keeps_all_columns():
    b=bound();model=c12.Model(None,None,grid());rule=f.rules(2,2,2,32)
    new=SparseFold(model,b,rule,component='dis',join_stride=16,chunk=1024)
    old=SparseFold(model,b,rule,component='dis',join_stride=16,chunk=1024,shared_factory=new.shared_factory)
    def all_panels(*args):
        edge,order=old.ordered_edges(*args)
        return edge,order,jnp.ones((edge.shape[0],edge.shape[1]-1),dtype=bool)
    old.plan_data=all_panels
    z=np.zeros(36);pt=np.array([1.5,1.,.8]);shared=new.shared_factory.prepare(z,True)
    a,ga,ca=old.evaluate(z,pt,True,shared=shared);v,g,c=new.evaluate(z,pt,True,shared=shared)
    assert sum(c)<sum(ca)
    np.testing.assert_allclose(v,a,rtol=2e-12,atol=1e-10)
    np.testing.assert_allclose(g,ga,rtol=2e-9,atol=1e-8)


def test_leibniz_derivative_includes_the_physical_cut_flux():
    b=FitSpec.from_dict({'free':[{'name':'Wcut','scale':.17}]}).bind()
    model=c12.Model(None,None,grid())
    rule=FusedRules(x=8,momentum=3,phi=8,join_stride=4,histogram_stride=4,derivative='leibniz')
    fold=FusedDisXFold(model,b,rule);z=np.array([(1.3-1.7)/.17]);point=np.array([1.5,.8,.7933533402912352])
    value,jac,_=fold.evaluate(z,point,True);h=1e-6
    fd=(fold.evaluate(z+h,point,False)[0]-fold.evaluate(z-h,point,False)[0])/(2*h)
    np.testing.assert_allclose(jac[:,0],fd,rtol=2e-4,atol=1e-7)
    fold.cut_index=None
    _,missing,_=fold.evaluate(z,point,True)
    assert value[1]>0 and abs(jac[1,0]-missing[1,0])>10


def test_log_coordinate_preserves_the_integral_and_discrete_derivative():
    b=FitSpec.from_dict({'free':[{'name':'Wcut','scale':.17},
                               {'name':'BY-B','scale':.03},
                               {'name':'NUCL-R0','scale':.14}]}).bind()
    model=c12.Model(None,None,grid());z=np.array([(1.3-1.7)/.17,.2,-2.])
    point=np.array([1.5,.8,.7933533402912352])
    settings=dict(x=4,momentum=4,phi=4,join_stride=16,histogram_stride=16)
    linear=FusedDisXFold(model,b,FusedRules(**settings))
    logarithmic=FusedDisXFold(model,b,FusedRules(**settings,momentum_coordinate='log'))
    value,jac,_=logarithmic.evaluate(z,point)
    reference,reference_jac,_=linear.evaluate(z,point)
    np.testing.assert_allclose(value,reference,rtol=1e-8,atol=1e-8)
    np.testing.assert_allclose(jac,reference_jac,rtol=1e-6,atol=1e-6)
    for i in range(len(z)):
        delta=np.eye(len(z))[i]*1e-5
        fd=(logarithmic.evaluate(z+delta,point,False)[0]-
            logarithmic.evaluate(z-delta,point,False)[0])/2e-5
        np.testing.assert_allclose(jac[:,i],fd,rtol=1e-5,atol=1e-5)
