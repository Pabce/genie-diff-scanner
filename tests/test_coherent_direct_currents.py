"""Literal native current branches and cap support of coherent pion models."""
from dataclasses import replace

import numpy as np
import pytest

from genie_diff_scanner.core.coherent_current import NATIVE_WEAK_MIX
from genie_diff_scanner.core.diffractive import EM_FLOOR, DiffractiveNumerics, compile_diffractive
from test_coherent_diffractive_heading14 import (
    H1, Current, Interaction, Status, Target, compile_coherent_ar,
    compile_coherent_bs, compile_coherent_bs_fm, compile_coherent_rs, load, parameters,
)

CARBON=Target(1000060120,12,6)


@pytest.mark.parametrize('compiler,manifest,observable,row',[
    (compile_coherent_rs,'coherent-rs-heading14-pcac-off','d2Sigma_dxdy',[2.,.005,.35]),
    (compile_coherent_bs,'coherent-bs-heading14-carbon','d2Sigma_dQ2dy',[2.,.08,.35]),
    (compile_coherent_bs_fm,'coherent-bs-fm-heading14-carbon','native_d3Sigma_dQ2dydt',[2.,.08,.35,.04]),
    (compile_diffractive,'diffractive-rein-shared-heading14','d3Sigma_dxdy_dt',[3.,.2,.35,.22]),
])
def test_weak_mix_is_exact_neutral_branch(compiler,manifest,observable,row):
    spec=load(manifest)
    dfr=compiler is compile_diffractive
    interaction=Interaction(-14,Current.NC,H1 if dfr else CARBON,'DFR' if dfr else 'COH',2212 if dfr else None)
    mixed=replace(interaction,current=Current.MIXED,native_channel=NATIVE_WEAK_MIX)
    nc=compiler(spec,interaction=interaction,observable=observable)
    op=compiler(spec,interaction=mixed,observable=observable)
    assert op.interaction==mixed and nc.free_parameters==op.free_parameters
    p=parameters(op,spec)
    nc_result, result=nc.evaluate(p,[row]), op.evaluate(p,[row])
    assert result.value_status[0,0]==Status.OK
    np.testing.assert_array_equal(result.total,nc_result.total)
    np.testing.assert_array_equal(op.jacobian(p,[row]),nc.jacobian(p,[row]))
    with pytest.raises((ValueError,NotImplementedError)):
        compiler(spec,interaction=replace(mixed,native_channel=None),observable=observable)
    with pytest.raises(ValueError,match='unique|Unique'):
        replace(op,free_parameters=(op.free_parameters[0],)*2).jacobian(p,[row])


@pytest.mark.parametrize('observable,good,bad',[
    ('d5Sigma_dEprime_dOmegaL_dOmegaPi',[3.,1.,.1,.4,.4],[3.,1.,.1,-.1,.4]),
    ('d2Sigma_dEprime_dcostheta',[3.,1.,.9],[3.,1.,1.1]),
    ('lepton_energy_angle_bin',[3.,1.,2.,.8,.9],[3.,1.,2.,.9,.8]),
    ('full_support_total',[3.],[-3.]),
])
def test_ar_weak_mix_structural_zero(observable,good,bad):
    mixed=Interaction(14,Current.MIXED,CARBON,'COH',native_channel=NATIVE_WEAK_MIX)
    op=compile_coherent_ar(load('coherent-ar-heading14-v1'),interaction=mixed,observable=observable)
    result=op.evaluate({},[good,bad])
    np.testing.assert_array_equal(result.value_status[0],[Status.PHYSICAL_ZERO,Status.INVALID_INPUT])
    assert result.total[0]==0. and np.isnan(result.total[1])
    assert op.jacobian({},[good]).shape==(1,0)
    assert op.vjp({},[good],[1.])[1].shape==(0,)


def test_inactive_equal_dfr_caps_keep_zero_derivative():
    from genie_diff_scanner.core.diffractive import CAP, ICAP
    spec=load('diffractive-rein-independent-heading14')
    op=compile_diffractive(spec,interaction=Interaction(14,Current.CC,H1,'DFR',2212),
                           observable='current_state_total',numerics=DiffractiveNumerics(order=4,fine_order=6),
                           free_parameters=(CAP,ICAP))
    p=parameters(op,spec)
    p.update({CAP:.001,ICAP:.001})
    assert op.evaluate(p,[[.3]]).gradient_status[0,0]==Status.PHYSICAL_ZERO
    np.testing.assert_array_equal(op.jacobian(p,[[.3]]),np.zeros((1,2)))


def test_dfr_direct_em_floor_and_incoming_energy():
    spec=load('diffractive-rein-direct-heading14')
    interaction=Interaction(11,Current.EM,H1,'DFR',2212)
    op=compile_diffractive(spec,interaction=interaction,observable='d3Sigma_dxdy_dt')
    assert EM_FLOOR in op.free_parameters
    p=parameters(op,spec)
    allowed=[3.,.2,.35,.22]
    cut=[3.,.005,.3,.15]
    result=op.evaluate(p,[allowed,cut,[.0001,.2,.3,.1]])
    np.testing.assert_array_equal(result.value_status[0],[Status.OK,Status.PHYSICAL_ZERO,Status.INVALID_INPUT])
    p[EM_FLOOR]=0.
    assert op.evaluate(p,[cut]).value_status[0,0]==Status.OK
    p[EM_FLOOR]=2*spec['constants']['proton_mass']*allowed[0]*allowed[1]*allowed[2]
    assert op.evaluate(p,[allowed]).gradient_status[0,0]==Status.UNDEFINED_DERIVATIVE
    assert np.all(np.isfinite(replace(op,free_parameters=('DFR-Ma',)).jacobian(p,[allowed])))
