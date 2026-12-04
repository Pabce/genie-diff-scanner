import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.models import photon_coherent as m
from genie_diff_scanner.models.high_energy_born import Constants as BornConstants
from genie_diff_scanner.core import Target,Status

C = m.Constants(BornConstants(1.16639e-5,80.385,91.1876,2.085,2.4952),
                .938272,.939565,.000511,.105658,1.77686,5.06773)
T = Target(1000060120,12,6)

def test_chart_boundaries_retain_native_log_mapping():
    mass=T.Z*C.proton_mass+(T.A-T.Z)*C.neutron_mass
    z=m.chart(1e5,.2,0.,0.,target_mass=mass,lepton_mass=C.muon_mass,mass_w=C.born.mass_w)
    np.testing.assert_allclose(z[0],z[7],rtol=2e-15)
    np.testing.assert_allclose(z[2],z[9],rtol=2e-15)
    zz=m.chart(1e5,.2,1.,1.,target_mass=mass,lepton_mass=C.muon_mass,mass_w=C.born.mass_w)
    np.testing.assert_allclose(zz[0],zz[8],rtol=2e-15)
    np.testing.assert_allclose(zz[2],zz[10],rtol=2e-15)

def test_invalid_input_precedes_unused_chart_arithmetic():
    fn=jax.jit(lambda e:m.prediction({},e,.1,.3,.4,target=T,probe_pdg=14,constants=C))
    for e in (-1.,0.,float('nan')):
        p=fn(e)
        assert p.value_status[0]==Status.INVALID_INPUT and np.isnan(p.values[0])

def test_native_negative_discriminant_is_regular_zero():
    mass=T.Z*C.proton_mass+(T.A-T.Z)*C.neutron_mass
    center=(C.muon_mass+C.born.mass_w)**2/(2*mass)
    assert m.discriminant(center,mass,C.muon_mass+C.born.mass_w)<0
    fn=lambda e:m.prediction({},e,.1,.3,.4,target=T,probe_pdg=14,constants=C)
    assert fn(center).value_status[0]==Status.PHYSICAL_ZERO
    assert jax.grad(lambda e:fn(e).values[0])(center)==0.

def test_flavor_sign_and_free_bit_do_not_duplicate_coherent_count():
    fn=lambda probe,free:m.prediction({},1e5,.1,.15,.15,target=T,probe_pdg=probe,constants=C,assume_free_nucleon=free)
    a=fn(14,False)
    assert a.value_status[0] <= Status.PHYSICAL_ZERO
    np.testing.assert_array_equal(a.values,fn(-14,True).values)
    assert a.gradient_status[0]==Status.UNQUALIFIED

def test_unknown_xml_or_unrepresented_process_is_explicit():
    with pytest.raises(ValueError):m.prediction({'scale':1},1e5,0,.5,.5,target=T,probe_pdg=14,constants=C)
    with pytest.raises(NotImplementedError):m.prediction({},1e5,0,.5,.5,target=T,probe_pdg=11,constants=C)
