import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.assets.tensors import Tensor
from genie_diff_scanner.core.contracts import Status
from genie_diff_scanner.models import mec_nieves as m
from genie_diff_scanner.models import mec_nieves_integrals as integral
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


def setup(*,probe=14,current='CC',channel='inclusive'):
    axis=jnp.array([.01,.2,.5,1.2]);values=jnp.broadcast_to(jnp.array([.5,.1,1.,-.2,.3]),(4,4,5))
    all_tensor=Tensor(axis,axis,values);pn_tensor=Tensor(axis,axis,.4*values)
    bundle=m.TensorBundle(all_tensor,all_tensor,pn_tensor)
    profile=m.Profile(m.Target(40,18),probe,1000200400,.005,current,channel)
    return bundle,profile,{profile.scale_key:1.}


@pytest.mark.parametrize('a,z,expected',[(4,2,1000060120),(6,3,None),(12,6,1000060120),(16,8,1000080160),(27,13,1000140280),(40,18,1000200400),(56,26,1000280560),(132,54,1000561120),(208,82,1001042080)])
def test_native_fallback_routes_are_discrete_and_exact_assets_override_them(a,z,expected):
    target=m.Target(a,z)
    assert m.resolve_tensor_target(target,set())==expected
    assert m.resolve_tensor_target(target,{target.pdg})==target.pdg


def test_pair_combinatorics_and_nonadditive_subsets():
    _,positive,_=setup();_,negative,_=setup(probe=-14)
    mixed,nn=m.pair_scaling(positive);mixed_negative,pp=m.pair_scaling(negative)
    np.testing.assert_allclose([mixed,nn,pp],[np.sqrt(18*22/(20*20)),np.sqrt(22*21/(20*19)),np.sqrt(18*17/(20*19))])
    assert mixed==mixed_negative and nn>mixed>pp
    bundle,profile,p=setup();pnprofile=m.Profile(profile.target,profile.probe,profile.tensor_target_pdg,profile.target_q_value,channel='pn')
    full=m.differential(bundle,profile,p,1.,.6,.85);pn=m.differential(bundle,pnprofile,p,1.,.6,.85)
    assert full.total>pn.total>0 and full.values.shape==(1,) and full.total.shape==()
    assert np.isnan(full.errors).all()


@pytest.mark.parametrize('current',['CC','NC'])
@pytest.mark.parametrize('probe',[12,-12,14,-14,16,-16])
def test_all_declared_weak_profiles_have_live_scale_derivatives(current,probe):
    bundle,profile,p=setup(probe=probe,current=current)
    energy=5. if abs(probe)==16 and current=='CC' else 1.;kinetic=energy-profile.final_mass-.3;cosine=.98 if energy==5. else .85
    fn=lambda scale:m.differential(bundle,profile,{profile.scale_key:scale},energy,kinetic,cosine).total
    value,derivative=jax.jit(jax.value_and_grad(fn))(1.)
    assert value>0;np.testing.assert_allclose(derivative,value,rtol=2e-14)


def test_missing_unsupported_invalid_and_zero_are_distinct():
    bundle,profile,p=setup()
    assert m.differential(None,profile,p,1.,.6,.85).value_status[0]==Status.MISSING_ASSET
    unsupported=m.Profile(m.Target(6,3),14,None,0.)
    assert m.differential(None,unsupported,p,1.,.6,.85).value_status[0]==Status.UNSUPPORTED
    bad=m.differential(bundle,profile,{profile.scale_key:-1.},1.,.6,-1.)
    assert bad.value_status[0]==Status.INVALID_INPUT and np.isnan(bad.total)
    zero=m.differential(bundle,profile,p,1.,.6,-1.)
    assert zero.value_status[0]==Status.PHYSICAL_ZERO and zero.total==0
    with pytest.raises(ValueError):m.differential(bundle,profile,dict(p,**{'CKM-Vud':.97417}),1.,.6,.85)


def test_shifted_tensor_clamp_does_not_replace_unshifted_native_support_guard():
    bundle,profile,p=setup();profile=m.Profile(profile.target,profile.probe,profile.tensor_target_pdg,.02,qvalue_shifter=True)
    p['QvalueShiftDefault']=1.
    # q0=.03 is in the unshifted guard; corrected q0=-.01 is clamped by the
    # native table. Positive first-row responses must not be replaced by zero.
    kinetic=1.-profile.final_mass-.03
    result=m.differential(bundle,profile,p,1.,kinetic,.95)
    assert result.total>0


def test_finite_projection_refines_and_its_scale_derivative_is_live():
    bundle,profile,p=setup();bounds=(.22,.26,.45,.51)
    def f(scale,order):return integral.integral_q0_q3(bundle,profile,{profile.scale_key:scale},1.,bounds,gauss_legendre(order)).total
    low=float(jax.jit(lambda s:f(s,4))(1.));high,derivative=jax.jit(jax.value_and_grad(lambda s:f(s,8)))(1.)
    assert high>0;np.testing.assert_allclose([low,derivative],high,rtol=2e-12)
    bad=integral.integral_q0_q3(bundle,profile,{profile.scale_key:-1.},1.,(.2,.3,2.,3.),gauss_legendre(2))
    assert bad.value_status[0]==Status.INVALID_INPUT


def test_native_total_domain_requires_live_q3max_and_pair_threshold():
    bundle,profile,p=setup();p['NSV-Q3Max']=1.2;rule=gauss_legendre(2)
    value=integral.native_total(bundle,profile,p,.05,rule)
    assert value.total==0 and value.value_status[0]==Status.PHYSICAL_ZERO
    invalid=integral.native_total(bundle,profile,{**p,profile.scale_key:-1.},.05,rule)
    assert invalid.value_status[0]==Status.INVALID_INPUT
    _,pair,_=setup(channel='pn')
    with pytest.raises(ValueError,match='threshold'):integral.native_total(bundle,pair,p,1.,rule)
    invalid=integral.native_total(bundle,pair,p,.05,rule,threshold_energy=.1,final_mass=jnp.nan)
    assert invalid.value_status[0]==Status.INVALID_INPUT


def test_signed_native_response_is_distinct_from_malformed_input_and_probability():
    from dataclasses import replace
    bundle,profile,p=setup()
    negative=m.TensorBundle(bundle.guard,bundle.all._replace(values=-bundle.all.values),bundle.pn._replace(values=-bundle.pn.values))
    strict=m.differential(negative,profile,p,1.,.6,.85)
    assert strict.value_status[0]==Status.UNQUALIFIED and np.isnan(strict.total)
    signed=m.differential(negative,replace(profile,signed_response=True),p,1.,.6,.85)
    assert signed.value_status[0]==Status.OK and signed.total<0
    bad=m.differential(negative,replace(profile,signed_response=True),{profile.scale_key:-1.},1.,.6,.85)
    assert bad.value_status[0]==Status.INVALID_INPUT
    projection=integral.integral_q0_q3(negative,replace(profile,signed_response=True),p,1.,(.22,.26,.45,.51),gauss_legendre(2))
    assert projection.total<0 and projection.value_status[0]==Status.OK
    rejected=integral.integral_q0_q3(negative,profile,p,1.,(.22,.26,.45,.51),gauss_legendre(2))
    assert rejected.value_status[0]==Status.UNQUALIFIED
