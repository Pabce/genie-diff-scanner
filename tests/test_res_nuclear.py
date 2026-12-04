from dataclasses import replace
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import res_nuclear as n


def test_regular_pauli_joins_match_values_and_first_two_derivatives():
    # Independent polynomial identities supply the interface limits. The two
    # branches differ by the cube of the moving interface, so they are C2.
    w, mass, pion, q2 = 1.3, .94, .14, .08
    k=np.sqrt(((w*w-mass*mass-q2)/(2*w))**2+q2)
    q=np.sqrt(((w*w-mass*mass+pion*pion)/(2*w))**2-pion*pion)
    f=lambda kf:n.pauli_factor(w,q2,kf,family='MK',nucleon_mass=mass,pion_mass=pion).value
    for boundary in ((k-q)/2,(k+q)/2):
        center=float(f(boundary))
        for distance in (1e-6,1e-7):
            for side in (-1,1):
                value,derivative=jax.jvp(f,(jnp.asarray(boundary+side*distance),),(jnp.asarray(1.),))
                assert np.isfinite(value) and np.isfinite(derivative)
                np.testing.assert_allclose(value,center,atol=1e-5,rtol=0)
        second=jax.grad(jax.grad(f))
        np.testing.assert_allclose(second(boundary-1e-8),second(boundary+1e-8),rtol=1e-5,atol=2e-4)


def test_inactive_pion_root_has_native_rs_factor_one_and_zero_ad():
    for family in ('RS','BSKLN'):
        f=lambda w:n.pauli_factor(w,.03,.22,family=family,nucleon_mass=.94,pion_mass=.14).value
        value,derivative=jax.jit(lambda w:jax.jvp(f,(w,),(jnp.asarray(1.),)))(1.01)
        assert value==1 and derivative==0
    # The same qrad<0 is explicitly clamped by MK rather than ignored.
    result=n.pauli_factor(1.01,.03,.22,family='MK',nucleon_mass=.94,pion_mass=.14)
    assert result.valid and result.value!=1


def test_singular_selected_overlap_is_not_algebraically_continued():
    # Exactly representable q=0,k=3/4,2*kF=k.
    result=n.pauli_factor(2.,0.,.375,family='MK',nucleon_mass=1.,pion_mass=1.)
    assert not result.valid and not result.regular and jnp.isnan(result.value)
    other=n.pauli_factor(2.,0.,.5,family='MK',nucleon_mass=1.,pion_mass=1.)
    assert other.valid and not other.regular and jnp.isfinite(other.value)


def test_selected_cell_is_live_and_mk_measure_selector_bypasses_it():
    spec=n.NuclearSpec('MK',13,6,2112,'WQ2ctp')
    def f(cell):
        table={1000060120:(.221,cell),1000080160:(.225,.225)}
        return n.multiplier(1.15,.02,spec=spec,nucleon_mass=.94,pion_mass=.14,table=table).value
    value,derivative=jax.jit(lambda x:jax.jvp(f,(x,),(jnp.asarray(1.),)))(.221)
    assert jnp.isfinite(value) and derivative!=0
    h=1e-6
    np.testing.assert_allclose(derivative,(f(.221+h)-f(.221-h))/(2*h),rtol=2e-8)
    for mode,expected in ((replace(spec,measure='WQ2ctpphi'),7),
                          (replace(spec,assume_free=True),1),
                          (replace(spec,use_pauli=False),7)):
        result=n.multiplier(1.15,.02,spec=mode,nucleon_mass=.94,pion_mass=.14)
        assert result.value==expected and result.valid and result.regular
    with pytest.raises(ValueError,match='resolved Fermi table'):
        n.multiplier(1.15,.02,spec=spec,nucleon_mass=.94,pion_mass=.14)


@pytest.mark.parametrize('field,value',[(0,jnp.inf),(1,jnp.nan),(1,-1.),(2,0.),(3,-1.),(4,jnp.nan)])
def test_malformed_active_inputs_are_not_physical_zeros(field,value):
    inputs=[1.3,.1,.22,.94,.14];inputs[field]=value
    result=n.pauli_factor(*inputs[:3],family='RS',nucleon_mass=inputs[3],pion_mass=inputs[4])
    assert not result.valid and jnp.isnan(result.value)


def test_static_target_and_measure_contracts():
    for args in (('MK',12,6,2212,'WQ2'),('RS',12,6,11,'WQ2'),('RS',1,0,2212,'WQ2')):
        with pytest.raises(ValueError):n.NuclearSpec(*args)
    spec=n.NuclearSpec('RS',40,18,2112,'WQ2',use_parametrization=True)
    kf,key=n.fermi_momentum(spec)
    assert key is None and .2<kf<.3
