"""Joint-measure checks beyond conditional histogram identities."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import nuclear_general as n,nuclear_radial as r
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre

P=n.LocalParameters(.5005,.40037,.2)
RP=r.RadialParameters(.55,.0317)
TARGET=n.Target(12,6)
MASS=.9382720813
SPEC=r.RadialSpec(n.HistogramSpec.at(P.pmax),momentum_dependent=True,force_positive=True)
RULE=gauss_legendre(8)

@pytest.mark.parametrize('target',[n.Target(4,2),n.Target(12,6),n.Target(16,8),n.Target(40,18),n.Target(208,82,True)])
def test_both_density_branches_native_level_roots(target):
    kind,(a,b)=n.density_parameters(target)
    peak=a*np.sqrt(max(0,1-1/b)) if kind=='mho' and b else 0.
    near_peak=(float(n.local_fermi_momentum(peak,target))+float(n.local_fermi_momentum(0.,target)))/2 if peak else float(n.local_fermi_momentum(0.,target))*.999
    levels=jnp.array([.05,.15,near_peak])
    roots=np.array(r.fermi_crossings(levels,target,15.))
    for i,level in enumerate(levels):
        for radius in roots[:,i]:
            if 0<radius<15:
                assert float(n.local_fermi_momentum(radius,target))==pytest.approx(float(level),rel=2e-13)
    if target.a in (12,16):assert roots[0,-1]>0


def test_positive_conditioning_preserves_radial_measure_and_correlations():
    got=jax.jit(lambda p:r.joint_statistics(p,RP,TARGET,MASS,SPEC,RULE))(P)
    signed_spec=r.RadialSpec(SPEC.histogram,momentum_dependent=True,force_positive=False)
    signed=jax.jit(lambda p:r.joint_statistics(p,RP,TARGET,MASS,signed_spec,RULE))(P)
    assert bool(got.valid) and bool(signed.valid)
    assert got.values[0]==pytest.approx(1,abs=2e-14)
    assert got.values[3]==pytest.approx(float(signed.values[3]),rel=2e-14)
    assert 0<float(got.mean_precondition_acceptance)<1
    assert got.values[4]>signed.values[4]
    assert abs(float(got.values[5]-got.values[2]*got.values[4]))>1e-5
    assert np.all(np.isnan(got.errors))


def test_conditional_nodes_use_live_truncated_bins():
    rule=r.conditional_rule(P,RP,TARGET,MASS,1.7,SPEC,gauss_legendre(6))
    assert bool(rule.valid)
    assert float(jnp.sum(rule.weights))==pytest.approx(1,abs=1e-14)
    assert float(jnp.min(jnp.where(rule.weights>0,rule.removal,jnp.inf)))>=0
    assert float(rule.acceptance)<1


def test_uniform_volume_exact_radius_moment_and_live_r0():
    spec=r.RadialSpec(SPEC.histogram,method='uniform_volume',momentum_dependent=True,force_positive=True)
    f=jax.jit(lambda size:r.joint_statistics(P,r.RadialParameters(size,RP.removal),TARGET,MASS,spec,RULE).values[3])
    size=1.4
    assert float(f(size))==pytest.approx(3/5*size**2*TARGET.a**(2/3),rel=1e-13)
    assert float(jax.grad(f)(size))==pytest.approx(6/5*size*TARGET.a**(2/3),rel=2e-12)


def test_empty_native_outer_region_is_not_renormalized_or_replaced():
    spec=r.RadialSpec(SPEC.histogram)
    got=jax.jit(lambda:r.joint_statistics(P._replace(src_fraction=0),r.RadialParameters(1.4,.025),TARGET,MASS,spec,RULE))()
    assert not bool(got.valid)
    assert float(got.invalid_radial_probability)>0
    assert np.all(np.isnan(got.values))
    assert float(got.partial_values[0]+got.invalid_radial_probability)==pytest.approx(1,abs=1e-14)
    with pytest.raises(ValueError,match='Empty native'):
        r.derivative_domain(P._replace(src_fraction=0),r.RadialParameters(1.4,.025),TARGET,MASS,spec,['r0'])


def test_all_moving_xml_derivatives_and_reverse_mode():
    r.derivative_domain(P,RP,TARGET,MASS,SPEC,['pmax','cutoff','src_fraction','r0','removal'])
    f=jax.jit(lambda x:r.joint_statistics(n.LocalParameters(*x[:3]),r.RadialParameters(*x[3:]),TARGET,MASS,SPEC,RULE).values)
    x=jnp.array((*P,*RP));ad=np.array(jax.jacfwd(f)(x));reverse=np.array(jax.jacrev(f)(x))
    assert np.all(np.isfinite(ad));np.testing.assert_allclose(ad,reverse,atol=1e-10)
    direction=jnp.array([.03,-.04,.1,.07,-.02]);h=1e-5
    fd=(np.array(f(x+h*direction))-np.array(f(x-h*direction)))/(2*h)
    np.testing.assert_allclose(ad@direction,fd,rtol=3e-6,atol=3e-9)


def test_checked_rule_does_not_invent_zero_numerical_error():
    checked=jax.jit(lambda:r.checked_statistics(P,RP,TARGET,MASS,SPEC,gauss_legendre(8),gauss_legendre(16)))()
    assert bool(checked.valid);assert np.all(np.isfinite(checked.errors))
    with pytest.raises(ValueError,match='larger'):
        r.checked_statistics(P,RP,TARGET,MASS,SPEC,RULE,RULE)


@pytest.mark.parametrize('field',['r0','removal'])
def test_invalid_inputs_do_not_become_valid_zero(field):
    got=jax.jit(lambda:r.joint_statistics(P,RP._replace(**{field:jnp.inf}),TARGET,MASS,SPEC,RULE))()
    assert not bool(got.valid) and np.all(np.isnan(got.values))


def test_derivative_boundaries_and_surface_scope_fail_explicitly():
    with pytest.raises(ValueError,match='surface'):
        r.RadialSpec(SPEC.histogram,method='coherent_surface')
    with pytest.raises(ValueError,match='topology'):
        r.derivative_domain(P._replace(pmax=.5),RP,TARGET,MASS,SPEC,['pmax'])
    with pytest.raises(ValueError,match='rounding'):
        p=P._replace(pmax=.1005,cutoff=.09)
        r.derivative_domain(p,RP,TARGET,MASS,r.RadialSpec(n.HistogramSpec.at(p.pmax)),['pmax'])
    with pytest.raises(NotImplementedError):
        r.derivative_domain(P,RP,TARGET,MASS,SPEC,['SRC-Ermv-sigma'])
