import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import Status
from genie_diff_scanner.models import coherent_ar_total_geometry as m
from genie_diff_scanner.models.coherent_ar_wrapper import Constants, support

C=Constants(.939,.13957,.13498,1e-8,2.568e27)
O=dict(target_mass=11.174,lepton_mass=.105658,direct_lepton_mass=.105658/.197327,
       direct_pion_mass=.13957/.197327,hbar=.197327,current='CC',constants=C)


def test_live_chart_has_correct_two_dimensional_measure_and_native_support():
    uv=jnp.array([.55,.3]);p=m.unit_square(1.,*uv,**O)
    assert p.value_status==Status.OK and p.gradient_status==Status.UNQUALIFIED
    fn=lambda z:jnp.array(m.unit_square(1.,*z,**O)[:2])
    determinant=abs(np.linalg.det(np.asarray(jax.jacfwd(fn)(uv))))
    np.testing.assert_allclose(p.measure,determinant,rtol=3e-14)
    accepted,x,y,q2=support(1.,p.lepton_energy,jnp.arccos(p.cosine),target_mass=O['target_mass'],lepton_mass=O['lepton_mass'],current='CC',constants=C)
    assert accepted and C.epsilon<x<1-C.epsilon
    np.testing.assert_allclose(p.q2,q2,rtol=3e-14)


def test_distinct_physical_and_direct_mass_bounds_remain_live():
    options=O|dict(direct_lepton_mass=.2/O['hbar'],direct_pion_mass=.25/O['hbar'])
    b=m.energy_bounds(1.,**options)
    np.testing.assert_allclose([b.lower,b.upper],[.2,.75],rtol=1e-15)
    fn=lambda masses:jnp.array(m.energy_bounds(1.,**(options|dict(direct_lepton_mass=masses[0],direct_pion_mass=masses[1])))[:2])
    np.testing.assert_allclose(jax.jacfwd(fn)(jnp.array([options['direct_lepton_mass'],options['direct_pion_mass']])),[[O['hbar'],0],[0,-O['hbar']]],rtol=1e-15)


def test_nc_charged_y_boundary_is_distinct_from_neutral_threshold():
    options=O|dict(lepton_mass=0.,direct_lepton_mass=0.,direct_pion_mass=.13498/O['hbar'],current='NC')
    b=m.energy_bounds(1.,**options)
    np.testing.assert_allclose([b.lower,b.upper],[C.epsilon,1-C.epsilon-C.pion_mass],rtol=1e-15)
    e=C.neutral_pion_mass+C.neutral_pion_mass**2/(2*O['target_mass'])
    assert m.energy_bounds(e,**options).value_status==Status.PHYSICAL_ZERO


def test_invalid_precedes_empty_and_open_chart_nodes_are_required():
    assert m.unit_square(.1,.5,.5,**O).value_status==Status.PHYSICAL_ZERO
    p=m.unit_square(.1,.5,.5,**(O|dict(target_mass=jnp.nan)))
    assert p.value_status==Status.INVALID_INPUT and np.isnan(p.measure)
    for u in (0.,1.,jnp.nan):assert m.unit_square(1.,u,.5,**O).value_status==Status.INVALID_INPUT
    fn=jax.jit(jax.grad(lambda e:m.unit_square(e,.5,.5,**O).measure))
    assert np.isfinite(fn(.1)) and fn(.1)==0.


def test_finite_derived_overflow_stays_unqualified():
    options=O|dict(hbar=1e200,direct_pion_mass=1e200)
    b=m.energy_bounds(1.,**options)
    assert b.value_status==Status.UNQUALIFIED
    point=m.unit_square(1.,.5,.5,**options)
    assert point.value_status==Status.UNQUALIFIED and np.isnan(point.measure)


def test_overflow_cannot_hide_behind_an_empty_transfer_comparison():
    options=O|dict(lepton_mass=0.,direct_lepton_mass=0.,current='NC')
    point=m.unit_square(1.7e308,.4,.5,**options)
    assert point.value_status==Status.UNQUALIFIED and np.isnan(point.measure)
    outside=m.transfer_bounds(1.7e308,0.,**options)
    assert outside.value_status==Status.PHYSICAL_ZERO
