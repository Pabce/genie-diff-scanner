from dataclasses import replace
from pathlib import Path

import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
import pytest
from scipy.special import spence

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, load_model_manifest
from genie_diff_scanner.core.bardin import LEPTON_BIN, LEPTON_SPECTRUM, NATIVE_CUT, NATIVE_TOTAL, POINT, RANGE
from genie_diff_scanner.models import bardin_imd

ROOT=Path(__file__).resolve().parents[1]
H=Target(1000010010,1,1)
AR=Target(1000180400,40,18)
ELECTRON=Target(11,0,0,'electron')


def model(observable,profile='native_qk31',target=H):
    path=ROOT/f'config/compiled-bardin-heading16-{profile}.json'
    return compile_model(load_model_manifest(path),interaction=Interaction(14,Current.CC,target,'IMD'),
                         observable=observable)


def test_converged_helper_mathematical_target_across_entire_argument_range():
    z=np.array([-1e5,-2000.,-1250.910981889254,-50.,-1.,-1e-8,0.,1e-8,.3,.99,1.])
    actual=jax.vmap(lambda z:bardin_imd.li2_truncated(z,order=128))(z)
    expected=spence(1-.01*z)-spence(1-.99*z)
    np.testing.assert_allclose(actual,expected,rtol=3e-12,atol=1e-15)


@pytest.mark.parametrize('profile',['converged','native_qk31'])
def test_broad_density_energy_and_xml_empty(profile):
    m=model(POINT,profile,AR)
    x=np.array([[10.,.03],[11.,.002],[21.,.29],[2000.,.7],[1e10,.92]])
    result=m.evaluate({},x)
    np.testing.assert_array_equal(result.value_status[0],[Status.PHYSICAL_ZERO,*[Status.OK]*4])
    energy=model(LEPTON_SPECTRUM,profile,AR)
    x2=np.column_stack((x[:,0],x[:,0]*(1-x[:,1])))
    np.testing.assert_allclose(energy.evaluate({},x2).total,result.total/x[:,0],
                               rtol=3e-13,atol=1e-28)
    assert energy.measure.units=='GeV^-3'
    assert m.jacobian({},x).shape==(len(x),0)
    np.testing.assert_array_equal(m.jvp({},x,[])[1],np.zeros(len(x)))
    assert m.vjp({},x,np.ones(len(x)))[1].shape==(0,)
    assert m.evaluate({},[[0.,.03]]).value_status[0,0]==Status.INVALID_INPUT


def test_native_cut_restored_count_and_no_angular_measure():
    e=[[21.],[101.]]
    literal=model(NATIVE_TOTAL,target=ELECTRON)
    fixed=model(NATIVE_CUT,target=ELECTRON)
    nuclear=model(NATIVE_TOTAL,target=AR)
    np.testing.assert_array_equal(literal.evaluate({},e).value_status[0],[Status.NATIVE_PLACEHOLDER]*2)
    np.testing.assert_allclose(nuclear.evaluate({},e).total,18*fixed.evaluate({},e).total,rtol=3e-13)
    with pytest.raises(NotImplementedError,match='angular'):
        model('lepton_energy_angle_bin')


@pytest.mark.parametrize('profile',['converged','native_qk31'])
def test_broad_energy_bin_support_and_empty_checks(profile):
    energy=model(LEPTON_BIN,profile)
    total=model(RANGE,profile)
    rows=[[11.,.1056583745,11.],[21.,.1056583745,21.],[500.,.1056583745,500.]]
    r=energy.evaluate({},rows)
    np.testing.assert_array_equal(r.value_status[0],[Status.OK]*3)
    np.testing.assert_allclose(r.total,total.evaluate({},[[r[0]] for r in rows]).total,rtol=3e-13)
    assert energy.evaluate({},[[21.,1.,1.]]).value_status[0,0]==Status.PHYSICAL_ZERO
    assert energy.evaluate({},[[21.,2.,1.]]).value_status[0,0]==Status.INVALID_INPUT
    with pytest.raises(ValueError):
        replace(energy,free_parameters=('invented',)).jacobian({},rows)


def test_installed_native_mesh_recovers_point_and_energy_spectrum():
    import platform
    import sys
    import jaxlib

    installed=(sys.platform=='darwin' and platform.machine()=='arm64'
               and platform.mac_ver()[0]=='27.0.1' and jax.default_backend()=='cpu'
               and (jax.__version__,jaxlib.__version__)==('0.12.0.1','0.12.0.1'))
    if not installed:
        pytest.skip('Exact installed mesh regression requires the recorded CPU x64 runtime')
    e=1e8
    y=.0007987787512310987
    point=model(POINT)
    result=point.evaluate({},[[e,y]])
    assert result.value_status[0,0]==Status.OK
    np.testing.assert_allclose(result.total,[3.924216907571111e-06],rtol=2e-8)
    energy=e*(1-y)
    transformed_y=1-energy/e
    expected=point.evaluate({},[[e,transformed_y]]).total/e
    spectrum=model(LEPTON_SPECTRUM)
    assert spectrum.evaluate({},[[e,energy]]).value_status[0,0]==Status.OK
    np.testing.assert_allclose(spectrum.evaluate({},[[e,energy]]).total,expected,rtol=3e-13)


def test_broad_arithmetic_failure_and_invalid_native_cut_are_distinct():
    point=model(POINT)
    assert point.evaluate({},[[1e308,.1]]).value_status[0,0]==Status.NONCONVERGED
    with pytest.raises(ValueError):
        point.vjp({},[[1e308,.1]],[1.])
    cut=model(NATIVE_CUT)
    statuses=cut.evaluate({},[[10.],[10.92316],[12.]]).value_status[0]
    np.testing.assert_array_equal(statuses,[Status.PHYSICAL_ZERO,Status.INVALID_INPUT,Status.OK])
