"""Independent area/derivative and status checks for stationary nuclear totals."""
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.contracts import Target,Status
from genie_diff_scanner.models import maid_nuclear_integrals as nuclear,maid_integrals as elementary
from genie_diff_scanner.models import maid_xsec as point,maid_rs_xsec as rs
from test_maid_integrals import P,RES,C,constant_child


def test_asymmetric_species_counts_with_live_analytic_area_and_reverse_derivative(monkeypatch):
    monkeypatch.setattr(point,'density',constant_child)
    monkeypatch.setattr(rs,'density',constant_child)
    target=Target(1000180400,40,18)
    for hit,count,mass in ((2212,18,C.proton_mass),(2112,22,C.neutron_mass)):
        for source in (None,'RSOriginal'):
            args=dict(target=target,hit=hit,resonance='P33(1232)',orbital=1,probe=11,
                lepton_mass=0.,constants=C,w_order=8,q_order=32,
                rs_source=source,pole_mass=1.233 if source else None)
            def actual(v):
                return nuclear.regular_total(P|{'PionMass':v[0],'Wcut':v[1]},RES,{},4.,**args).value
            def exact(v):
                low=mass+v[0];high=v[1];s=mass*mass+8*mass;coefficient=8*mass/s
                return count*((coefficient*s-C.q2_min)*(high-low)-coefficient*(high**3-low**3)/3)
            vector=jnp.asarray([.14,1.6]);r=nuclear.regular_total(P,RES,{},4.,**args)
            assert r.value_status==Status.OK and r.gradient_status==Status.UNQUALIFIED and np.isnan(r.error)
            np.testing.assert_allclose(jax.jit(actual)(vector),exact(vector),rtol=3e-13)
            np.testing.assert_allclose(jax.jacfwd(actual)(vector),jax.jacfwd(exact)(vector),rtol=3e-12)
            np.testing.assert_allclose(jax.jacrev(actual)(vector),jax.jacfwd(exact)(vector),rtol=3e-12)


def test_child_failure_empty_and_scale_overflow_preserve_status(monkeypatch):
    target=Target(1000180400,40,18)
    for value,status,expected in ((jnp.nan,Status.INVALID_INPUT,Status.INVALID_INPUT),
                                  (jnp.nan,Status.UNQUALIFIED,Status.UNQUALIFIED),
                                  (0.,Status.PHYSICAL_ZERO,Status.PHYSICAL_ZERO),
                                  (1e308,Status.OK,Status.UNQUALIFIED)):
        monkeypatch.setattr(elementary,'regular_total',lambda *a,**k:elementary.Result(jnp.asarray(value),jnp.asarray(status),jnp.asarray(Status.UNQUALIFIED),jnp.asarray(jnp.nan)))
        result=nuclear.regular_total({},RES,{},4.,target=target,hit=2112)
        assert result.value_status==expected
        assert (result.value==0) if expected==Status.PHYSICAL_ZERO else jnp.isnan(result.value)
    with pytest.raises(ValueError):nuclear.regular_total({},RES,{},4.,target=Target(1000010010,1,1),hit=2212)
