import math
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets.tensors import Tensor, read_tensor, interpolate
from genie_diff_scanner.models.qe_c12 import (
    Model, Parameters, density, value_and_jacobian, require_parameters, load_c12,
    OK, NONSMOOTH, INVALID, NONCONVERGED, GEV2_TO_NB,
)
from genie_diff_scanner.observables.qe_bins import Bin, integrate_bin, bin_value_and_jacobian, checked_bin
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def constant_model():
    a=jnp.array([0.,.125,.5,2.])
    w=jnp.broadcast_to(jnp.array([4.,0.,1.,0.,0.]),(4,4,5))
    return Model(Tensor(a,a,w),Tensor(a,a,w*.2))


def table_file(tmp_path,text):
    p=tmp_path/'tensor.dat';p.write_text(text);return p


def test_reader_layout_and_irregular_axes(tmp_path):
    values=np.arange(20).reshape(4,5)
    p=table_file(tmp_path,'comment\n6 12 QE_EM 2 2\n0 0 .1 1 .02 .3\n'+' '.join(map(str,values.ravel())))
    a=read_tensor(p)
    np.testing.assert_allclose(a.tensor.values,values.reshape(2,2,5))
    np.testing.assert_allclose(a.tensor.q0,[0,.1]);np.testing.assert_allclose(a.tensor.q3,[.02,.3])
    with pytest.raises(ValueError,match='hash'):read_tensor(p,expected_sha256='bad')


@pytest.mark.parametrize('text',[
    'no newline', 'comment\n6 12 QE_EM 2',
    'comment\n6 12 QE_EM 2 2\n0 0 0 0 0 .1\n',
    'comment\n6 12 QE_EM 2 2\n7 0 .1 0 0 .1\n',
    'comment\n6 12 QE_EM 2 2\n0 0 .1 0 0 .1\n'+'0 '*15,
    'comment\n6 12 QE_EM 2 2\n0 0 .1 0 0 .1\n'+'nan '*20,
])
def test_malformed_tables_fail_even_with_compatibility_policy(tmp_path,text):
    p=table_file(tmp_path,text)
    for policy in ('strict','g21_verified_zero_tail'):
        with pytest.raises(ValueError):read_tensor(p,policy=policy)


def test_nonuniform_bilinear_and_coordinate_derivatives():
    x=np.array([0.,.1,.4]);y=np.array([0.,.3,.8]);xx,yy=np.meshgrid(x,y,indexing='ij')
    v=2+3*xx+4*yy+5*xx*yy;t=Tensor(jnp.array(x),jnp.array(y),jnp.repeat(jnp.array(v)[...,None],5,axis=2))
    np.testing.assert_allclose(interpolate(t,.23,.51),2+3*.23+4*.51+5*.23*.51)
    g=jax.grad(lambda a,b:interpolate(t,a,b)[0],argnums=(0,1))(.23,.51)
    np.testing.assert_allclose(g,[3+5*.51,4+5*.23])
    np.testing.assert_allclose(interpolate(t,-.1,1.),interpolate(t,0.,.8))
    for i,a in enumerate(x):
        for k,b in enumerate(y):np.testing.assert_allclose(interpolate(t,a,b),v[i,k])


def test_contraction_against_independent_scalar_formula():
    p=Parameters();e=.56;ep=.42;c=.9;m=p.electron_mass
    k=math.sqrt(e*e-m*m);kp=math.sqrt(ep*ep-m*m);q3sq=k*k+kp*kp-2*k*kp*c;q2=q3sq-(e-ep)**2
    # Explicit native Wxx/2 and Z/2, separately from table interpolation.
    expected=3*2*math.pi*(2*ep*p.alpha/q2)**2*((q2/q3sq)**2*4*(1+c)/2+((1-c)+q2*(1+c)/2/q3sq)/2)*GEV2_TO_NB
    r=density(constant_model(),p,e,ep,c)
    assert r.status==OK;np.testing.assert_allclose(r.species,[expected,.2*expected],rtol=1e-13)


def test_exposed_parameters_and_cancellation():
    model=constant_model();p=Parameters();r,g=value_and_jacobian(model,p,.56,.42,.9)
    np.testing.assert_allclose(g.scale,r.species)
    np.testing.assert_allclose(g.alpha,2*r.species/p.alpha)
    np.testing.assert_array_equal(g.carbon_removal_energy,[0,0]);np.testing.assert_array_equal(g.q2_min,[0,0])
    for name,h in [('electron_mass',1e-6),('scale',1e-5),('alpha',1e-7)]:
        plus=density(model,p._replace(**{name:getattr(p,name)+h}),.56,.42,.9).species
        minus=density(model,p._replace(**{name:getattr(p,name)-h}),.56,.42,.9).species
        np.testing.assert_allclose(getattr(g,name),(plus-minus)/(2*h),rtol=2e-5,atol=1e-4)
    assert require_parameters(['QEL-EM-XSecScale'])==('scale',)
    for name in ('RES-Mv','tensor_internal_parameters','FermiMomentumTable','QvalueShifterAlg'):
        with pytest.raises(NotImplementedError):require_parameters([name])
    with pytest.raises(NotImplementedError):load_c12('unused','unused',target=1000180400)


@pytest.mark.parametrize('e,ep,c',[(.56,.6,.9),(.56,.0001,.9),(.56,.42,1.1),(float('nan'),.42,.9)])
def test_invalid_kinematics_are_not_physical_zero(e,ep,c):
    r,g=value_and_jacobian(constant_model(),Parameters(),e,ep,c)
    assert r.status==INVALID and np.isnan(r.species).all() and np.isnan(np.asarray(g)).all()


def test_physical_zeros_and_nonsmooth_status():
    model=constant_model();p=Parameters()
    for e,ep,c in [(.56,.42,.99999),(3.,.4,-.2)]:
        r,g=value_and_jacobian(model,p,e,ep,c);assert r.status==OK
        np.testing.assert_array_equal(r.species,0);np.testing.assert_array_equal(np.asarray(g),0)
    r,g=value_and_jacobian(model,p,.625,.5,.9)  # exact q0 knot
    assert r.status==NONSMOOTH and np.isnan(np.asarray(g)).all()
    # Equivalent decimal kinematics can miss an exact knot by a few ulps.
    r,g=value_and_jacobian(model,p,.625+2e-16,.5,.9)
    assert r.status==NONSMOOTH and np.isnan(np.asarray(g)).all()


def test_bin_boundary_gradient_from_independent_leibniz_integral():
    model=constant_model();p=Parameters(q2_min=.03);b=Bin(.39,.47,.85,1.)
    f=jax.jit(bin_value_and_jacobian)
    r,g=f(model,p,.56,b,gauss_legendre(12))
    nodes,weights=np.polynomial.legendre.leggauss(80);eps=.39+.08*(nodes+1)/2
    vals=[]
    for ep in eps:
        kf=np.sqrt(ep*ep-p.electron_mass**2);c=(.56**2+kf*kf-(.56-ep)**2-p.q2_min)/(2*.56*kf)
        vals.append(-np.asarray(density(model,p,.56,ep,c-1e-12).species)/(2*.56*kf))
    expected=.04*np.einsum('i,ij->j',weights,vals)
    np.testing.assert_allclose(g.q2_min,expected,rtol=1e-9)
    np.testing.assert_allclose(g.scale,r.species,rtol=1e-12)
    np.testing.assert_array_equal(g.carbon_removal_energy,0)
    assert np.isfinite(np.asarray(g)).all()
    # A zero-width/invalid bin and a valid empty-support bin are distinct.
    assert integrate_bin(model,p,.56,Bin(.4,.4,.85,1.),gauss_legendre(4)).status==INVALID
    empty=integrate_bin(model,p,3.,Bin(.3,.4,-1.,-.9),gauss_legendre(4))
    assert empty.status==OK;np.testing.assert_array_equal(empty.species,0)


def test_bin_error_gate_and_vectorization():
    model=constant_model();p=Parameters(q2_min=.03);b=Bin(.39,.47,.85,1.)
    r=checked_bin(model,p,.56,b,gauss_legendre(8),gauss_legendre(16))
    assert r.prediction.status==OK
    r=checked_bin(model,p,.56,b,gauss_legendre(2),gauss_legendre(4),rtol=0,atol=0,grad_rtol=0,grad_atol=0)
    assert r.prediction.status==NONCONVERGED and np.isnan(np.asarray(r.jacobian)).all()
    vec=jax.jit(jax.vmap(lambda ep:density(model,p,.56,ep,.9).species))(jnp.array([.4,.42,.45]))
    assert vec.shape==(3,2) and np.isfinite(vec).all()


def test_bin_support_topology_is_not_an_accepted_gradient():
    r=checked_bin(constant_model(),Parameters(),.56,Bin(.4,.56,.8,.9),gauss_legendre(4),gauss_legendre(8))
    assert r.prediction.status==NONSMOOTH
    assert np.isfinite(r.prediction.species).all() and np.isnan(np.asarray(r.jacobian)).all()
