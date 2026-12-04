"""Common checked surfaces introduced by original heading 14."""
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core.contracts import Current, Interaction, Status, Target, load_model_manifest
from genie_diff_scanner.core.coherent_ar import compile_coherent_ar, CoherentARNumerics
from genie_diff_scanner.core.coherent_bs import compile_coherent_bs, CoherentBSNumerics
from genie_diff_scanner.core.coherent_bs_fm import compile_coherent_bs_fm, CoherentBSFMNumerics
from genie_diff_scanner.core.coherent_rs import compile_coherent_rs, CoherentRSNumerics
from genie_diff_scanner.core.diffractive import compile_diffractive, DiffractiveNumerics

ROOT=Path(__file__).resolve().parents[1]
AR40=Target(1000180400,40,18)
PB208=Target(1000822080,208,82)
H1=Target(1000010010,1,1)


def load(name):
    return load_model_manifest(ROOT/'config'/f'{name}.json')


def parameters(model,spec):
    return {k:spec['parameters'][k] for k in model.parameter_names}


def test_ar_heavy_outgoing_and_empty_xml_operators():
    assert jax.config.x64_enabled
    spec=load('coherent-ar-heading14-v1')
    interaction=Interaction(-16,Current.CC,PB208,'COH')
    model=compile_coherent_ar(spec,interaction=interaction,observable='d2Sigma_dEprime_dcostheta')
    row=[[8.,7.366465365477269,.9946355758918437]]
    result=model.evaluate({},row)
    assert result.value_status[0,0]==Status.OK
    assert 7e-10<float(result.total[0])<2e-9
    assert model.jacobian({},row).shape==(1,0)
    np.testing.assert_array_equal(model.jvp({},row,[])[1],[0.])
    assert model.vjp({},row,[1.])[1].shape==(0,)
    with pytest.raises(ValueError):
        replace(model,free_parameters=('invented',)).jacobian({},row)
    numerical=CoherentARNumerics(order=4,fine_order=6,transfer_orders=(4,6),polar_orders=(4,6))
    bins=compile_coherent_ar(spec,interaction=interaction,observable='lepton_energy_angle_bin',numerics=numerical)
    status=bins.evaluate({},[[8.,1.,1.,-1.,1.],[8.,2.,1.,-1.,1.]]).value_status[0]
    np.testing.assert_array_equal(status,[Status.PHYSICAL_ZERO,Status.INVALID_INPUT])


@pytest.mark.parametrize('family,compiler,numerics,observable,empty',[
    ('coherent-rs-heading14-pcac-off',compile_coherent_rs,CoherentRSNumerics(order=4,fine_order=6),
     'xy_bin',[3.,.25,.25,.3,.5]),
    ('coherent-bs-heading14-rs',compile_coherent_bs,CoherentBSNumerics(order=4,fine_order=6),
     'q2y_bin',[3.,.08,.08,.3,.5]),
    ('coherent-bs-fm-heading14-rs',compile_coherent_bs_fm,CoherentBSFMNumerics(order=4,fine_order=6),
     'q2yt_bin',[3.,.08,.08,.3,.5,.02,.1]),
])
def test_coherent_broad_empty_and_invalid(family,compiler,numerics,observable,empty):
    spec=load(family)
    interaction=Interaction(-14,Current.NC,AR40,'COH')
    model=compiler(spec,interaction=interaction,observable=observable,numerics=numerics,free_parameters=())
    p=parameters(model,spec)
    assert model.measure.kind=='integral'
    assert model.evaluate(p,[empty]).value_status[0,0]==Status.PHYSICAL_ZERO
    assert model.jacobian(p,[empty]).shape==(1,0)
    broken=list(empty);broken[1]=broken[2]+.01
    assert model.evaluate(p,[broken]).value_status[0,0]==Status.INVALID_INPUT


def test_dfr_cap_face_and_finite_bins():
    spec=load('diffractive-rein-shared-heading14')
    interaction=Interaction(-14,Current.NC,H1,'DFR',2212)
    numerical=DiffractiveNumerics(order=8,fine_order=12,relative_tolerance=.01,derivative_tolerance=.01)
    model=compile_diffractive(spec,interaction=interaction,observable='xyt_bin',numerics=numerical,
                              free_parameters=('phase::DFR-t-max',))
    p=parameters(model,spec)
    zero=[[3.,.2,.2,.4,.6,.04,.3]]
    assert model.evaluate(p,zero).value_status[0,0]==Status.PHYSICAL_ZERO
    assert model.jacobian(p,zero)[0,0]==0.
    with pytest.raises(ValueError):
        model.jacobian(p,[[3.,.3,.2,.4,.6,.04,.3]])


def test_fm_full_support_resolves_small_t_without_owner_cap():
    spec=load('coherent-bs-fm-heading14-carbon')
    target=Target(1000080160,16,8)
    model=compile_coherent_bs_fm(spec,interaction=Interaction(-12,Current.NC,target,'COH'),
                                observable='full_support_total',free_parameters=())
    assert model.parameter_names==('COH-Ma','COH-Ro','CabibboAngle')
    result=model.evaluate(parameters(model,spec),[[1.5]])
    assert result.value_status[0,0]==Status.OK
    np.testing.assert_allclose(result.total,[1.6981716608935631e-12],rtol=2e-6,atol=1e-30)


def test_dfr_threshold_keeps_fixed_xml_zero_and_independent_point_owner_inactive():
    spec=load('diffractive-rein-independent-heading14')
    interaction=Interaction(14,Current.CC,H1,'DFR',2212)
    num=DiffractiveNumerics(order=4,fine_order=6)
    total=compile_diffractive(spec,interaction=interaction,observable='current_state_total',numerics=num)
    m=spec['constants']['proton_mass']
    c=spec['phase_constants']
    opening=((.5*(c['proton_mass']+c['neutron_mass'])+c['pion_mass']+spec['lepton_masses']['14'])**2-m*m)/(2*m)
    result=total.evaluate(parameters(total,spec),[[opening]])
    assert result.value_status[0,0]==result.gradient_status[0,0]==Status.PHYSICAL_ZERO
    np.testing.assert_array_equal(total.jvp(parameters(total,spec),[[opening]],[1.,1.,1.,1.])[1],[0.])

    point=compile_diffractive(spec,interaction=interaction,observable='d3Sigma_dxdy_dt',
                              free_parameters=('DFR-Ma',))
    p=parameters(point,spec)
    row=[[3.,.2,.3,p['phase::DFR-t-max']]]
    assert 'integrator::DFR-t-max' not in point.parameter_names
    assert point.parameter_registry[-1].activity=='inactive'
    assert point.evaluate(p,row).gradient_status[0,0]==Status.OK
    cap=replace(point,free_parameters=('phase::DFR-t-max',))
    assert cap.evaluate(p,row).gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
    with pytest.raises(ValueError):
        cap.jacobian(p,row)


def test_fm_nonzero_over_zero_angular_ratio_is_excluded_on_physical_sheet():
    spec=load('coherent-bs-fm-heading14-rs')
    interaction=Interaction(14,Current.NC,Target(1000010020,2,1),'COH')
    row=[[3.,.1,1/6,0.]]
    for observable in ('d3Sigma_dQ2dydt','native_d3Sigma_dQ2dydt'):
        model=compile_coherent_bs_fm(spec,interaction=interaction,observable=observable)
        p=parameters(model,spec)
        p['COH-Ro']=.5
        r=model.evaluate(p,row)
        assert r.value_status[0,0]==r.gradient_status[0,0]==Status.PHYSICAL_ZERO
        negative_pion=model.evaluate(p,[[3.,.1,1/6,10.]])
        if observable.startswith('native_'):
            np.testing.assert_allclose(negative_pion.total,[2.3663497773562113e-26],rtol=3e-9,atol=1e-34)
        else:
            assert negative_pion.value_status[0,0]==Status.PHYSICAL_ZERO


def test_dfr_literal_negative_pion_sheet_and_positive_projection():
    spec=load('diffractive-rein-shared-heading14')
    interaction=Interaction(14,Current.CC,H1,'DFR',2212)
    row=[[3.,.2,.3,3.]]
    raw=compile_diffractive(spec,interaction=interaction,observable='d3Sigma_dxdy_dt',
                            free_parameters=('DFR-Beta',))
    p=parameters(raw,spec)
    p['phase::DFR-t-max']=3.
    r=raw.evaluate(p,row)
    np.testing.assert_allclose(r.total,[3.5618573000419806e-20],rtol=3e-9,atol=1e-30)
    np.testing.assert_allclose(raw.jacobian(p,row)[0,0],-3.*r.total[0],rtol=2e-13,atol=1e-32)
    physical=compile_diffractive(spec,interaction=interaction,observable='physical_d3Sigma_dxdy_dt')
    assert physical.evaluate(p,row).value_status[0,0]==Status.PHYSICAL_ZERO
