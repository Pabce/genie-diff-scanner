"""Legacy owning consumer of the independently witnessed accepted Local atom."""
from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from test_nuclear_qel_local import fixture
from genie_diff_scanner.models import nuclear_qel_local as local,nuclear_general as n,nuclear_radial as radial
from genie_diff_scanner.models import nuclear_qel_invariants as angular,nuclear_qel_total_operators as operators,nuclear_qel_total as owner
from genie_diff_scanner.models import free_weak as weak
from genie_diff_scanner.core.contracts import Status


def test_empty_accepted_owner_has_held_rate_and_live_removal():
    p,medium,spec=fixture();lp=n.LocalParameters(1.0005,.70037,0.)
    rp=radial.RadialParameters(1.4,.0317)
    rs=radial.RadialSpec(n.HistogramSpec.at(lp.pmax),momentum_dependent=True,force_positive=True)
    radius=8.;kf=n.local_fermi_momentum(radius,spec.target,hbarc=medium.local_hbarc)
    assert n.local_empty_histogram(lp,kf,rs.histogram)
    def fold(offset):
        return local.fixed_radius(p,lp,rp._replace(removal=offset),medium,spec,rs,.8,radius,
            angular_method='shifted-transfer',momentum_order=2,orientation_order=2,angular_order=32).total
    def held(offset):
        er=n.local_removal_energy(0.,kf,weak.NEUTRON_MASS,offset,momentum_dependent=True)
        state=local.state(jnp.asarray(0.),er,jnp.asarray(0.),radius,medium,spec)
        return angular.integral(p,state,spec,.8,order=32).total
    actual=jax.jit(jax.value_and_grad(fold))(.0317)
    expected=jax.jit(jax.value_and_grad(held))(.0317)
    np.testing.assert_allclose(actual,expected,rtol=2e-13)
    for method in ('beam','shifted-transfer'):
        prediction,flags=local.fixed_radius(p,lp,rp,medium,spec,rs,.8,radius,
            angular_method=method,momentum_order=2,orientation_order=2,
            angular_order=32,_boundary_details=True)
        assert prediction.gradient_status[0]!=Status.UNDEFINED_DERIVATIVE
        assert flags==0
    for step in (1e-5,3e-6):
        np.testing.assert_allclose(actual[1],(fold(.0317+step)-fold(.0317-step))/(2*step),rtol=2e-7)
    old=local.fixed_radius(p,lp,rp,medium,spec,rs,.8,radius,
        measure_profile='native_public_probability',angular_method='shifted-transfer',
        momentum_order=2,orientation_order=2,angular_order=4)
    assert old.value_status[0]==Status.INVALID_INPUT and np.isnan(old.total)


def test_legacy_checked_radius_domain_accepts_atom_but_not_src_activation():
    _,medium,spec=fixture();lp=n.LocalParameters(1.0005,.70037,0.);rp=radial.RadialParameters(4.,.0317)
    rs=radial.RadialSpec(n.HistogramSpec.at(lp.pmax),method='uniform_volume',force_positive=True)
    ospec=owner.Spec(spec,rs)
    assert operators._domain('r0',lp,rp,medium,ospec,.8,10.,weak.NEUTRON_MASS)==Status.OK
    assert operators._domain('src_fraction',lp,rp,medium,ospec,.8,10.,weak.NEUTRON_MASS)==Status.UNDEFINED_DERIVATIVE


def test_absent_recoil_species_is_a_zero_density_query():
    _,medium,spec=fixture();spec=replace(spec,target=n.Target(2,2,False),probe_pdg=-14)
    state=local.state(jnp.asarray(0.),jnp.asarray(.02),jnp.asarray(0.),1.,medium,spec)
    assert state.kf_initial>0 and state.kf_final==0 and state.pauli_kf==0
