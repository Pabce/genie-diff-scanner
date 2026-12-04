import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.numerics import genie_spline as spline
from genie_diff_scanner.models import photon_res as model
from genie_diff_scanner.models.high_energy_born import Constants
from genie_diff_scanner.core import Target,Status

C=Constants(1.16639e-5,80.385,91.1876,2.085,2.4952)
P={'Xsec-Wmin':2.,'Q2Grid-Min':1.,'XGrid-Min':1e-9}
T=Target(1000060120,12,6)

def test_nonuniform_cubic_and_live_knot_values():
    x=jnp.asarray([.01,.08,.2,.37,.75,1.]);poly=lambda q:2+q+q*q+.5*q**3
    s=spline.prepare(x,poly(x));q=jnp.linspace(.01,1,31)
    np.testing.assert_allclose(spline.evaluate(s,q),poly(q),rtol=2e-14)
    slope=jax.grad(lambda shift:spline.evaluate(spline.prepare(x,poly(x)+shift),.43))(0.)
    np.testing.assert_allclose(slope,1.,rtol=2e-14)

def test_native_zero_neighbor_asymmetry_and_signed_values():
    x=jnp.arange(5,dtype=jnp.float64)
    s=spline.prepare(x,jnp.asarray([3.,0.,2.,2.,2.]))
    assert spline.evaluate(s,.25)==.75
    assert spline.evaluate(s,0.)==3.
    assert spline.evaluate(s,-.1)==0.
    s=spline.prepare(x,-jnp.ones(5))
    np.testing.assert_allclose(spline.evaluate(s,2.2),-1.)

def fixture():
    x=jnp.asarray([1e-9,1e-6,1e-3,.1,1.])
    return {(2212,12):spline.prepare(x,jnp.ones_like(x)*.1)}

def call(tables=None,params=None,energy=1e5,free=False):
    return model.prediction(fixture() if tables is None else tables,P if params is None else params,energy,.2,.4,target=T,hit_pdg=2212,probe_pdg=12,outgoing_pdg=11,hit_mass=.938272,outgoing_mass=.000511,constants=C,assume_free_nucleon=free)

def test_species_count_and_missing_asset_are_distinct():
    a=call();b=call(free=True)
    assert a.value_status[0]==Status.OK
    np.testing.assert_allclose(a.values,6*b.values,rtol=2e-14)
    with pytest.raises(ValueError,match='asset missing'):call(tables={})

def test_own_xml_closure_and_input_validation():
    with pytest.raises(ValueError,match='three owning'):call(params={'Xsec-Wmin':2.})
    p=call(energy=-1.)
    assert p.value_status[0]==Status.INVALID_INPUT and np.isnan(p.values[0])

def test_native_xmin_cut_is_not_missing_table():
    p=call(params={**P,'XGrid-Min':.9})
    assert p.value_status[0]==Status.PHYSICAL_ZERO and p.values[0]==0.


def test_bare_target_has_no_implicit_nuclear_multiplicity():
    with pytest.raises(ValueError,match='nuclear target'):
        model.prediction(fixture(),P,1e5,.2,.4,target=Target(2212,1,1,kind='nucleon'),hit_pdg=2212,probe_pdg=12,outgoing_pdg=11,hit_mass=.938272,outgoing_mass=.000511,constants=C)
