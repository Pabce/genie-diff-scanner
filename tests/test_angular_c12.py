"""Algebraic angular contraction against the independent per-angle kernels."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_em,res_basis,dis_em,dis_join
from genie_diff_scanner.observables import angular_c12 as angular,prepared_c12 as old,c12,inelastic_c12 as f
from genie_diff_scanner.observables.sparse_c12 import dis_node as reference_dis
from genie_diff_scanner.inference.fit_spec import FitSpec
from test_res_dis import grid


def binding():
    path=Path(__file__).parents[1]/'config/xml-fit-all-supported.json'
    return FitSpec.from_dict(json.loads(path.read_text())).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))


@pytest.mark.parametrize('neutron',[False,True])
def test_res_energy_polynomial_has_all_native_resonances(neutron):
    p=f.Parameters();rule=f.rules(2,2,4,64)
    norms=res_em.normalizations(p.res,p.common,rule.normalization)
    w=1.54;q2=.32;energy=2.1
    raw=res_basis.energy_coefficients(p.common,w,q2,neutron)
    coef=jnp.tensordot(jnp.array([1.,1/energy,1/energy**2]),raw,axes=(0,0))
    width=res_em.line_shape(w,jnp.asarray(p.res.masses),jnp.asarray(p.res.widths),jnp.asarray(res_em.ORBITAL),p.common)
    upper=jnp.asarray(p.res.masses)+jnp.minimum(jnp.asarray(p.res.nwidths)[jnp.asarray(res_em.INDEX)],p.res.nwidths[1])*jnp.asarray(p.res.widths)
    actual=jnp.sum(jnp.where(w<=upper,coef*width[None,:]/norms[None,:],0.),axis=1)
    expected=res_basis.coefficients(p.res,p.common,energy,w,q2,neutron,norms)
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=1e-11)


@pytest.mark.parametrize('neutron',[False,True])
@pytest.mark.parametrize('order',[4,6])
def test_angular_nodes_preserve_all36_and_moving_node_derivatives(neutron,order):
    bound=binding();g=grid();rule=f.rules(2,4,order,64)
    point=jnp.array([1.5,.8,.7933533402912352])
    def compare(vector):
        p=bound.unpack(vector[:36]).inelastic;pn,w=vector[-2:]
        norms=res_em.normalizations(p.res,p.common,rule.normalization);join=dis_join.build(p.dis,p.common,neutron)
        new_res,positive=angular.res_node(g,p,point,pn,w,neutron,rule,norms)
        ref_res,_,_,ref_positive=old.node(g,p,*point,pn,w,neutron,rule,norms)
        direct_res,_=angular.res_value(p,point,pn,w,neutron,rule,norms)
        q2=angular.geometry(p,point,pn,w,neutron).q2;r=p.res
        basis=jnp.array([r.omega,1.,1/r.omega,1/r.omega**2])*r.scale/(1+q2/r.mv**2)**4
        new_dis=angular.dis_node(g,p,point,pn,w,neutron,rule,join,certified=True)
        ref_dis=reference_dis(g,p,point,pn,w,neutron,rule,join)
        return jnp.stack([jnp.r_[new_res,new_dis,direct_res],jnp.r_[ref_res,ref_dis,jnp.dot(ref_res,basis)]])
    vector=jnp.r_[jnp.linspace(-.03,.03,36).at[20].set(.1),.18,1.25]
    value=jax.jit(compare)(vector);jac=jax.jit(jax.jacrev(compare))(vector)
    np.testing.assert_allclose(value[0],value[1],rtol=3e-13,atol=1e-10)
    np.testing.assert_allclose(jac[0],jac[1],rtol=3e-10,atol=2e-8)


@pytest.mark.parametrize('neutron',[False,True])
def test_dis_shared_structure_and_native_positivity(neutron):
    p=binding().unpack(jnp.zeros(36)).inelastic;rule=f.rules(2,2,4,64)
    point=jnp.array([1.5,.8,.7933533402912352]);pn=.18;w=1.25
    join=dis_join.build(p.dis,p.common,neutron);g=grid()
    for sign in (1.,-1.):
        gg=g._replace(coefficients=sign*g.coefficients)
        geom=angular.geometry(p,point,pn,w,neutron,True)
        x=geom.q2/(w*w-geom.mass*geom.mass+geom.q2)
        structure=dis_em.structure_functions(gg,p.dis,p.common,x,geom.q2,neutron)
        v=angular.dis_node_from_structure(p,point,pn,w,neutron,rule,join,structure,certified=True)
        expected=reference_dis(gg,p,point,pn,w,neutron,rule,join)
        np.testing.assert_allclose(v,expected,rtol=3e-13,atol=1e-10)
        if sign<0:assert v==0.


def test_dis_empty_support_and_fallback_remain_physical_zeros():
    p=binding().unpack(jnp.zeros(36)).inelastic;rule=f.rules(2,2,4,64);g=grid()
    join=dis_join.build(p.dis,p.common,False);point=jnp.array([1.5,.8,.7933533402912352])
    for w in (.95,2.7):
        expected=reference_dis(g,p,point,.18,w,False,rule,join)
        for certified in (False,True):
            actual=angular.dis_node(g,p,point,.18,w,False,rule,join,certified=certified)
            np.testing.assert_array_equal(actual,expected)
            assert actual==0


@pytest.mark.parametrize('neutron',[False,True])
@pytest.mark.parametrize('sign',[1.,-1.])
def test_direct_x_density_preserves_finite_mass_values_and_all_derivatives(neutron,sign):
    bound=binding();table=grid();rule=f.rules(2,2,6,64)
    point=jnp.array([1.5,.8,.7933533402912352])
    def both(vector):
        p=bound.unpack(vector[:36]).inelastic;pn,x=vector[-2:];c=p.common
        en=angular.nuclear_c12.bound_energy(p.nuclear,pn,neutron);m2=en*en-pn*pn
        _,kf,_,q3,q2,_=angular.b.lab_kinematics(c,*point)
        w=jnp.sqrt(m2+q2*(1/x-1));join=dis_join.build_polynomial(p.dis,c,neutron)
        structure=jnp.asarray(dis_em.structure_functions(table,p.dis,c,x,q2,neutron))*sign
        reference=angular.dis_node_from_structure(p,point,pn,w,neutron,rule,join,structure,certified=True)*q2/(2*w*x*x)
        factor=3*c.alpha**2*jnp.pi*kf*p.dis.scale*angular.GEV2_TO_NB/(2*jnp.sin(p.dis.weinberg_angle)**4*angular.mass(c,neutron)*q2*q2*q3)
        actual=angular.dis_x_moment(p,point,pn,x,neutron,rule,join,structure*angular.b.nuclear_factor(p.nuclear_dis,x))*factor/(pn*x)
        return jnp.array([actual,reference])
    vector=jnp.r_[jnp.linspace(-.03,.03,36).at[20].set(.1),.18,.4]
    value=jax.jit(both)(vector);jac=jax.jit(jax.jacrev(both))(vector)
    np.testing.assert_allclose(value[0],value[1],rtol=5e-13,atol=1e-9)
    np.testing.assert_allclose(jac[0],jac[1],rtol=3e-10,atol=1e-7)
    if sign<0:np.testing.assert_array_equal(value,0.)
    else:assert value[0]>0
