from dataclasses import replace
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.composition import compile_sum
from genie_diff_scanner.core.contracts import load_model_manifest
from genie_diff_scanner.core.strange_pais import KEYS, POINT

ROOT = Path(__file__).resolve().parents[1]
C12 = Target(1000060120, 12, 6)
PROTON = Target(2212, 1, 1, 'nucleon')
X = [[2., .2], [2., 1.]]


def model(hyperon=3122, *, hit=2212, target=C12, probe=-14, current=Current.CC,
          free=False, frozen=False, **kwargs):
    label = 'assume-free' if free else 'stationary'
    path = ROOT/f'config/compiled-strange-pais-{label}.json'
    spec = load_model_manifest(path) if frozen else json.loads(path.read_text())
    interaction = Interaction(probe, current, target, 'StrangeQE', hit, f'hyperon_pdg={hyperon}')
    return compile_model(spec, interaction=interaction, observable=POINT, **kwargs), spec


def test_all_xml_and_source_inactive_selection():
    m, s = model(frozen=True)
    p = dict(s['parameters'])
    assert m.parameter_names == KEYS and len(KEYS) == 43
    assert len(m.inactive_parameters) == 15 and len(m.free_parameters) == 28
    assert all(entry.activity == ('inactive' if entry.key in m.inactive_parameters else 'active')
               for entry in m.parameter_registry)
    changed = {**p, **{k: p[k]+.3 for k in m.inactive_parameters}}
    np.testing.assert_array_equal(m.evaluate(p, X).total, m.evaluate(changed, X).total)
    with pytest.raises(ValueError):
        m.evaluate({**p, 'AnomMagnMoment-N': np.nan}, X)
    for selected in ((m.inactive_parameters[0],), ('SU3-D', 'SU3-D'), ('unknown',)):
        with pytest.raises(ValueError, match='unique active'):
            model(free_parameters=selected)
        with pytest.raises(ValueError, match='unique active'):
            replace(m, free_parameters=selected).jacobian(p, X)
    assert not model(3212)[0].inactive_parameters


def test_manifest_guard_and_caller_metadata_mutation():
    m, s = model()
    expected, frozen = model(frozen=True)
    s['selectors']['assume_free_nucleon'] = True
    s['constants']['cc_lepton_masses']['14'] = 100.
    s['parameters']['CabibboAngle'] = 0.
    p = frozen['parameters']
    np.testing.assert_array_equal(m.evaluate(p, X).total, expected.evaluate(p, X).total)
    for key, value in (('observable', 'native_integral'),
                       ('interaction', replace(m.interaction, native_channel=None))):
        kwargs = {'observable': POINT, 'interaction': m.interaction, key: value}
        with pytest.raises((ValueError, NotImplementedError)):
            compile_model(frozen, **kwargs)
    s['selectors']['UseElFFTransverseEnhancement'] = True
    with pytest.raises(NotImplementedError):
        compile_model(s, interaction=m.interaction, observable=POINT)


def test_raw_and_checked_support_clip_and_validity():
    m, s = model()
    p = s['parameters']
    threshold = ((1.11568+.1056583745)**2-.938272081**2)/(2*.938272081)
    points = [[2., .2], [threshold, .2], [.1, -.2], [2., -.2], [np.nan, .2]]
    raw, checked = m.raw_prediction(p, points), m.evaluate(p, points)
    expected = [Status.OK, Status.PHYSICAL_ZERO, Status.PHYSICAL_ZERO,
                Status.UNSUPPORTED, Status.INVALID_INPUT]
    np.testing.assert_array_equal(raw.value_status[0], expected)
    np.testing.assert_array_equal(checked.gradient_status[0], expected)
    np.testing.assert_array_equal(raw.gradient_status[0, :3], [Status.UNQUALIFIED]*3)
    np.testing.assert_array_equal(m.jacobian(p, points[1:3]), np.zeros((2, 28)))
    assert m.evaluate({**p, 'SU3-D': -p['SU3-F']}, points[1:2]).value_status[0, 0] == Status.INVALID_INPUT
    clipped = {**p, 'CabibboAngle': 0.}
    assert m.evaluate(clipped, X).value_status[0, 0] == Status.PHYSICAL_ZERO
    assert m.evaluate(clipped, X).gradient_status[0, 0] == Status.UNQUALIFIED
    with pytest.raises(ValueError, match='Derivative unavailable'):
        m.jacobian(clipped, X)


def test_hit_species_count_free_bit_nc_and_process_zero():
    m, s = model()
    p = s['parameters']
    x = [[2., .2]]
    single, _ = model(target=PROTON, free=True)
    nuclear_free, _ = model(free=True)
    bare, _ = model(target=PROTON)
    mismatch, _ = model(hit=2112)
    assert m.measure.normalization == 'per_nucleus' and m.measure.coordinates == ('Q2',)
    assert single.measure.normalization == 'per_nucleon'
    np.testing.assert_allclose(m.evaluate(p, x).total, 6*single.evaluate(p, x).total, rtol=1e-14)
    np.testing.assert_array_equal(nuclear_free.evaluate(p, x).total, single.evaluate(p, x).total)
    assert bare.evaluate(p, x).value_status[0, 0] == Status.PHYSICAL_ZERO
    assert mismatch.evaluate(p, [[2., -.2]]).value_status[0, 0] == Status.PHYSICAL_ZERO
    nc, _ = model(3212, probe=-16, current=Current.NC)
    cc, _ = model(3212, probe=-16)
    assert nc.evaluate(p, x).value_status[0, 0] == Status.OK
    assert cc.evaluate(p, x).value_status[0, 0] == Status.PHYSICAL_ZERO


def test_selected_empty_and_checked_composition():
    m, s = model(free_parameters=('SU3-F', 'CabibboAngle'))
    p = s['parameters']
    j = m.jacobian(p, X)
    d, w = np.array([-.4, .7]), np.array([.6, -.1])
    np.testing.assert_allclose(m.jvp(p, X, d)[1], j@d, rtol=3e-11, atol=1e-27)
    np.testing.assert_allclose(m.vjp(p, X, w)[1], np.asarray(w)@j, rtol=3e-11, atol=1e-27)
    empty = replace(m, free_parameters=())
    assert empty.jacobian(p, X).shape == (2, 0)
    assert empty.vjp(p, X, w)[1].shape == (0,)
    np.testing.assert_array_equal(empty.jvp(p, X, [])[1], [0., 0.])
    summed = compile_sum({'pais': m}, required_components=('pais',),
                         parameter_bindings={'pais': {k: k for k in KEYS}})
    np.testing.assert_allclose(summed.jacobian(p, X), j, rtol=3e-11, atol=1e-27)
    with pytest.raises(ValueError, match='Derivative unavailable'):
        summed.vjp({**p, 'CabibboAngle': 0.}, X, w)


def test_extreme_fixed_zero_does_not_poison_reverse_operator():
    m, s = model(free_parameters=('CabibboAngle', 'SU3-F'))
    p = s['parameters']
    regular = [[2., .2]]
    vetoed = [[1e-200, .2]]
    mixed = regular + vetoed
    np.testing.assert_array_equal(m.evaluate(p, mixed).value_status, [[Status.OK, Status.PHYSICAL_ZERO]])
    np.testing.assert_array_equal(m.raw_prediction(p, mixed).gradient_status, [[Status.UNQUALIFIED]*2])
    j = np.asarray(m.jacobian(p, regular))
    np.testing.assert_allclose(m.jacobian(p, mixed), np.vstack((j, np.zeros((1, 2)))),
                               rtol=3e-13, atol=1e-27)
    d = np.array([.7, -.3])
    np.testing.assert_allclose(m.jvp(p, mixed, d)[1], [(j@d)[0], 0.], rtol=3e-13, atol=1e-27)
    value, reverse = m.vjp(p, mixed, [-.3, .8])
    np.testing.assert_allclose(value, m.evaluate(p, mixed).total, rtol=3e-13, atol=1e-27)
    np.testing.assert_allclose(reverse, -.3*j[0], rtol=3e-13, atol=1e-27)
    np.testing.assert_array_equal(m.vjp(p, vetoed, [.8])[1], np.zeros(2))


def test_pais_total_copy_and_stationary_outgoing_bins():
    from genie_diff_scanner.core.compiled import Numerics
    _, spec = model(free=True)
    interaction = Interaction(-14,Current.CC,C12,'StrangeQE',2212,'hyperon_pdg=3122')
    p = spec['parameters']
    options = {'interaction':interaction,'free_parameters':('SU3-F',),
               'numerics':Numerics(order=64,relative_tolerance=3e-7,absolute_tolerance=1e-25)}
    total = compile_model(spec,observable='total',**options)
    split = compile_model(spec,observable='support_split_total',**options)
    energy_bin = compile_model(spec,observable='lepton_energy_bin',**options)
    angular_bin = compile_model(spec,observable='lepton_energy_angle_bin',**options)
    energy = 2.0
    split_value = float(split.evaluate(p,[[energy]]).total[0])
    assert split_value > 0.
    np.testing.assert_allclose(total.evaluate(p,[[energy]]).total[0],6*split_value,rtol=2e-7)
    np.testing.assert_allclose(energy_bin.evaluate(p,[[energy,0.,energy]]).total[0],split_value,rtol=2e-7)
    rows = [[energy,0.,energy,-1.,.5],[energy,0.,energy,.5,1.]]
    np.testing.assert_allclose(np.sum(angular_bin.evaluate(p,rows).total),split_value,rtol=2e-7)
    value, direction = split.jvp(p,[[energy]],[1.])
    np.testing.assert_allclose(split.vjp(p,[[energy]],[1.])[1],direction,rtol=3e-13)
    assert value[0] == split_value and direction[0] != 0.
    assert total.evaluate(p,[[.05]]).value_status[0,0] == Status.PHYSICAL_ZERO


def test_moving_pais_preserves_stationary_limit_and_partitions_outgoing_support():
    from genie_diff_scanner.core.compiled import Numerics
    old, spec = model(free_parameters=('SU3-F',))
    moving = {**spec, 'selectors': {**spec['selectors'], 'state_representation':'hit_four_vector'}}
    opts = {'interaction':old.interaction,'free_parameters':('SU3-F',),
            'numerics':Numerics(order=24,relative_tolerance=3e-6,absolute_tolerance=1e-25)}
    params = spec['parameters']
    density = compile_model(moving,observable=POINT,**opts)
    cabibbo = compile_model(moving,observable=POINT,**{**opts,'free_parameters':('CabibboAngle',)})
    stationary = [2.,0.,0.,0.,spec['constants']['hit_masses']['2212']]
    cabibbo_value = cabibbo.evaluate(params,[stationary+[.2]]).total[0]
    cabibbo_slope = cabibbo.jacobian(params,[stationary+[.2]])[0,0]
    np.testing.assert_allclose(cabibbo_slope,2*cabibbo_value/np.tan(params['CabibboAngle']),rtol=3e-13)
    np.testing.assert_allclose(density.evaluate(params,[stationary+[.2]]).total,
                               old.evaluate(params,[[2.,.2]]).total,rtol=3e-13)
    assert density.evaluate(params,[[2.,0.,0.,1.2,.95,.2]]).value_status[0,0] == Status.INVALID_INPUT

    total = compile_model(moving,observable='total',**opts)
    outgoing = compile_model(moving,observable='lepton_energy_angle_bin',**opts)
    row = [2., .16,-.08,.22,.91]
    bins = [row+[0.,3.,-1.,.55],row+[0.,3.,.55,1.]]
    np.testing.assert_allclose(np.sum(outgoing.evaluate(params,bins).total),
                               total.evaluate(params,[row]).total[0],rtol=3e-7)
