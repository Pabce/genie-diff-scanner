"""Support inversion and moving-boundary checks for the reordered DIS fold."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_c12,inelastic_bound as b,dis_em
from genie_diff_scanner.observables import c12,inelastic_c12 as f
from genie_diff_scanner.observables.dis_x_c12 import (Rules,DisXFold,mass_squared,
    momentum_from_mass_squared,cosine_roots)
from genie_diff_scanner.inference.fit_spec import FitSpec
from test_res_dis import grid


@pytest.mark.parametrize('neutron',[False,True])
def test_bound_mass_inverse_and_derivative(neutron):
    p=f.Parameters();mom=jnp.array([.01,.1,.18,.26])
    native=nuclear_c12.bound_energy(p.nuclear,mom,neutron)**2-mom*mom
    np.testing.assert_allclose(mass_squared(p,mom,neutron),native,rtol=3e-14,atol=3e-14)
    fn=lambda pp:momentum_from_mass_squared(p,mass_squared(p,pp,neutron),neutron)
    np.testing.assert_allclose(jax.vmap(fn)(mom),mom,rtol=2e-12,atol=1e-13)
    np.testing.assert_allclose(jax.vmap(jax.grad(fn))(mom),1.,rtol=2e-12)
    # A mass above the p=0 mass has no physical momentum root.
    assert momentum_from_mass_squared(p,2.,neutron)==0.


@pytest.mark.parametrize('neutron',[False,True])
def test_cosine_roots_are_actual_polar_support_boundaries(neutron):
    p=f.Parameters();point=jnp.array([1.5,.9,.8]);xs=jnp.array([.42,.5,.58])
    roots=np.asarray(cosine_roots(p,point,xs,neutron));_,_,q0,q3,q2,_=b.lab_kinematics(p.common,*point)
    checked=0
    for x,row in zip(xs,roots):
        for pn in row:
            if 1e-6<pn<.3:
                en=nuclear_c12.bound_energy(p.nuclear,pn,neutron)
                cosine=(2*en*q0-q2/x)/(2*pn*q3)
                np.testing.assert_allclose(abs(cosine),1.,rtol=2e-12,atol=2e-12);checked+=1
    assert checked>=2


def test_live_reconstructed_w_boundary_derivative():
    p=f.Parameters();point=jnp.array([1.5,.9,.8]);q2=b.lab_kinematics(p.common,*point)[4]
    pdg=p.common.proton_mass;cut=1.3;pn=.18;m=jnp.sqrt(mass_squared(p,pn,False))
    x=q2/(q2+m/pdg*(cut*cut-pdg*pdg));d=q2*(1/x-1)
    fn=lambda w:momentum_from_mass_squared(p,(pdg*d/(w*w-pdg*pdg))**2,False)
    np.testing.assert_allclose(fn(cut),pn,rtol=2e-13)
    h=1e-6;np.testing.assert_allclose(jax.grad(fn)(cut),(fn(cut+h)-fn(cut-h))/(2*h),rtol=2e-7)
    assert abs(float(jax.grad(fn)(cut)))>1


def test_reordered_fold_keeps_physical_zero_and_invalid_separate():
    model=c12.Model(None,None,grid());bound=FitSpec.from_dict({'free':['Wcut']}).bind()
    fold=DisXFold(model,bound,Rules())
    value,jac,counts=fold.evaluate(np.zeros(1),[2.222,2.1,.999])
    np.testing.assert_array_equal(value,0.);np.testing.assert_array_equal(jac,0.);assert counts==[]
    with pytest.raises(ValueError,match='Invalid kinematics'):fold.evaluate(np.zeros(1),[1.,1.1,.9])
    with pytest.raises(ValueError):Rules(x=1)
