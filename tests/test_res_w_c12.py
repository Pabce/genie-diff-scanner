"""Direct W-outer RES algebra, artificial-knot tangents and live parameters."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_em
from genie_diff_scanner.observables import angular_c12 as angular,inelastic_c12 as f,c12,res_w_c12 as rw
from genie_diff_scanner.inference.fit_spec import FitSpec


def bound36():
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    return FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))


@pytest.mark.parametrize('neutron',[False,True])
def test_bin_moments_contract_to_original_angular_physics(neutron):
    point=jnp.array([1.501,.741,np.cos(np.deg2rad(37.5))]);rule=f.rules(3,8,6,32)
    p=f.Parameters();norms=res_em.normalizations(p.res,p.common,rule.normalization)
    def compare(w):
        lo,hi=rw.momentum_interval(p,point,w,neutron);lo=jnp.maximum(lo,.2);hi=jnp.minimum(hi,.201)
        pn=lo+(hi-lo)*rule.momentum.nodes
        old=1000*(hi-lo)*jnp.dot(rule.momentum.weights,jax.vmap(lambda pp:angular.res_value(p,point,pp,w,neutron,rule,norms)[0])(pn))
        moments=rw.bin_moments(p,point,w,200,neutron,rule)
        new=jnp.dot(moments,rw.hadronic(p,w,angular.geometry(p,point,.2,w,neutron).q2,neutron,norms))
        return jnp.array([old,new])
    values,tangent=jax.jvp(compare,(jnp.asarray(1.4),),(jnp.asarray(1.),))
    np.testing.assert_allclose(values[0],values[1],rtol=2e-13)
    np.testing.assert_allclose(tangent[0],tangent[1],rtol=2e-12)


def test_artificial_peak_at_moving_cap_carries_cap_tangent_on_both_sides():
    p=f.Parameters();point=jnp.array([1.501,.5,np.cos(np.deg2rad(37.5))])
    def edges(n2):
        r=p.res._replace(nwidths=(p.res.nwidths[0],p.res.nwidths[1],n2))
        return rw.boundaries(p._replace(res=r),point,False,.269,jnp.empty(0))
    value,gradient=jax.jvp(edges,(jnp.asarray(.4),),(jnp.asarray(1.),))
    tied=np.isclose(value,1.52,rtol=0,atol=2e-14)
    assert tied.sum()>=2
    np.testing.assert_allclose(np.asarray(gradient)[tied],.2,atol=2e-13)


def test_all36_fd_including_cap_peak_coincidence_and_non_nominal_radius():
    bound=bound36();direct=rw.RESWFold(None,bound,rw.Rules(3,4,6,32,support_stride=1))
    point=np.array([1.501,.5,np.cos(np.deg2rad(37.5))]);z=np.zeros(36)
    for name,value in [('MaxNWidthForN2Res',.4),('NUCL-R0',.8)]:
        i=next(i for i,c in enumerate(bound.controls) if c.name==name);z[i]=(value-bound.centers[i])/bound.spec.free[i].scale
    value,jac,_=direct.evaluate(z,point)
    assert np.isfinite(value).all() and np.isfinite(jac).all()
    for i in range(36):
        delta=np.eye(36)[i]*1e-5
        numerical=(direct.evaluate(z+delta,point,False)[0]-direct.evaluate(z-delta,point,False)[0])/2e-5
        np.testing.assert_allclose(jac[:,i],numerical,rtol=3e-4,atol=.015,err_msg=bound.controls[i].name)
    radius=next(i for i,c in enumerate(bound.controls) if c.name=='NUCL-R0')
    assert abs(jac[0,radius])>1e-6


def test_physical_zero_and_invalid_inputs_remain_distinct():
    bound=bound36();direct=rw.RESWFold(None,bound)
    value,jac,counts=direct.evaluate(np.zeros(36),[1.,1.,1.])
    np.testing.assert_array_equal(value,0.);np.testing.assert_array_equal(jac,0.);assert counts==[]
    with pytest.raises(ValueError,match='kinematics'):direct.evaluate(np.zeros(36),[1.,2.,.8])


@pytest.mark.parametrize('args',[{'w':1},{'support_stride':-1},{'boundary_neighbors':True}])
def test_rule_validation(args):
    with pytest.raises(ValueError):rw.Rules(**args)


def test_new_moving_support_dependency_is_rejected_explicitly():
    from types import SimpleNamespace
    bound=SimpleNamespace(controls=[SimpleNamespace(canonical='inelastic.nuclear.target_mass')])
    with pytest.raises(NotImplementedError,match='boundary derivative'):
        rw.RESWFold(None,bound)
