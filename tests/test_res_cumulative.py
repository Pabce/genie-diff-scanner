"""Native-bin inversion, live RES primitives and explicit cache dependencies."""
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_basis,nuclear_c12,inelastic_bound as b
from genie_diff_scanner.observables import c12,inelastic_c12 as f,res_cumulative as rc
from genie_diff_scanner.inference.fit_spec import FitSpec


def all_bound():
    spec=json.loads((Path(__file__).parents[1]/'config/xml-fit-all-supported.json').read_text())
    return FitSpec.from_dict(spec).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))


@pytest.mark.parametrize('point',[(1.5,.9,.8),(.4,.32,.95)])
def test_inverse_support_matches_original_cosine_inequality(point):
    p=f.Parameters();point=jnp.asarray(point);pn=np.linspace(.0011,.30,317)
    for n in (False,True):
        _,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point)
        en=np.asarray(nuclear_c12.bound_energy(p.nuclear,pn,n))
        center=en*en-pn*pn+2*en*float(q0)-float(q2);spread=2*pn*float(q3)
        for w in np.linspace(.94,1.8,79):
            lo,hi=map(float,rc.momentum_interval(p,point,w,n))
            actual=(pn>=lo)&(pn<=hi)
            expected=(w*w>=center-spread)&(w*w<=center+spread)
            np.testing.assert_array_equal(actual,expected)


def test_packed_coefficients_omit_only_exact_structural_zeros():
    p=f.Parameters();rng=np.random.default_rng(61)
    for n in (False,True):
        powers,resonances=rc.coefficient_indices(p.common,n);mask=np.ones((4,18),dtype=bool);mask[powers,resonances]=False
        assert len(powers)==26
        for w,q2 in zip(rng.uniform(1.01,3.,12),rng.uniform(.02,4.,12)):
            coefficients=np.asarray(res_basis.energy_coefficients(p.common,w,q2,n))
            np.testing.assert_array_equal(coefficients[:,mask],0.)


def test_primitive_retains_all_live_dependencies_and_fd(tmp_path):
    bound=all_bound();point=np.array([1.501,.741,np.cos(np.deg2rad(37.5))])
    plan=rc.prepare_point(bound.fixed.inelastic,point,tmp_path/'plan',rc.Settings(4,2,6,4))
    fold=rc.CumulativeFold(bound,plan);z=np.zeros(36)
    for name,target in [('Wcut',1.4),('NUCL-R0',.8),('MaxNWidthForN0Res',.6)]:
        i=next(i for i,c in enumerate(bound.controls) if c.name==name);z[i]=(target-bound.centers[i])/bound.spec.free[i].scale
    values,jac,_=fold.evaluate(z,point,True)
    assert np.isfinite(values).all() and np.isfinite(jac).all()
    for i in range(36):
        delta=np.eye(36)[i]*1e-5
        fd=(fold.evaluate(z+delta,point,False)[0]-fold.evaluate(z-delta,point,False)[0])/2e-5
        np.testing.assert_allclose(jac[:,i],fd,rtol=3e-5,atol=3e-5)
    ri=next(i for i,c in enumerate(bound.controls) if c.name=='NUCL-R0')
    assert abs(jac[0,ri])>1e-7
    # Changing a fixed physical dependency is a failed plan, never a false zero.
    changed=bound.fixed.inelastic._replace(nuclear=bound.fixed.inelastic.nuclear._replace(density_a=1.7))
    assert np.isnan(rc.value(plan,changed,rc.gauss_legendre(32)))
    with pytest.raises(ValueError,match='dependency or numerical setting'):
        rc.prepare_point(changed,point,tmp_path/'plan',rc.Settings(4,2,6,4))
    with pytest.raises(ValueError,match='point mismatch'):fold.evaluate(z,point+np.array([0,.001,0]),False)
    # A completed checkpoint reloads the same primitive and metadata.
    restored=rc.prepare_point(bound.fixed.inelastic,point,tmp_path/'plan',rc.Settings(4,2,6,4))
    for a,bvalue in zip(plan,restored):np.testing.assert_array_equal(a,bvalue)


def test_physical_zero_and_invalid_preparation_are_distinct(tmp_path):
    bound=all_bound();point=np.array([1.,1.,1.])
    plan=rc.prepare_point(bound.fixed.inelastic,point,tmp_path/'zero',rc.Settings(1,2,2,2))
    value,jac,_=rc.CumulativeFold(bound,plan).evaluate(np.zeros(36),point,True)
    np.testing.assert_array_equal(value,0.);np.testing.assert_array_equal(jac,0.)
    with pytest.raises(ValueError,match='kinematics'):
        rc.prepare_point(bound.fixed.inelastic,[1.,2.,1.],tmp_path/'invalid')
