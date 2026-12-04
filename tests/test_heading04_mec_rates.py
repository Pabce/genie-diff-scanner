"""The empirical shape integral and the normal NC rate retain different measures."""
import json
from pathlib import Path

import jax
import numpy as np

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.models import free_weak, mec_empirical
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre


MEC = Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/mec-general'
ARGON = Target(1000180400, 40, 18)


def test_empirical_common_finite_shape_box_preserves_live_cut_and_measure():
    p = {'EmpiricalMEC-Mq2d': .4, 'EmpiricalMEC-Mass': 2.15,
         'EmpiricalMEC-Width': .05, 'EM-Q2-min': .02}
    constants = dict(cluster_mass=1.877837494, final_mass=.00051099895, alpha=1/137.03599976)
    spec = dict(schema_version=1, algorithm='genie::EmpiricalMECPXSec2015', configuration='Default',
                reference_profile='Finite box of source-native empirical EM weight', parameters=p, assets=[],
                constants=constants)
    reaction = Interaction(11, Current.EM, ARGON, 'MEC', 2000000201)
    key = 'EM-Q2-min'
    bounds = (2.1, 2.2, .01, .2)
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='native_W_Q2_shape_box', free_parameters=(key,))
        assert model.measure.units == 'native_shape_weight*GeV^3'
        assert model.measure.normalization == 'per_hit_cluster'
        points = [[1., *bounds]]
        value, derivative = model.jvp(p, points, [1.])
        rule = gauss_legendre(32)
        expected = mec_empirical.shape_box_integral({k:v for k,v in p.items() if k != key}, 1., bounds, rule, rule,
                    current=Current.EM, em_q2_min=p[key], **constants).value
        np.testing.assert_allclose(value, expected, rtol=1e-13)
        step = 1e-6
        delta = model.evaluate({**p, key:p[key]+step}, points).total-model.evaluate({**p, key:p[key]-step}, points).total
        np.testing.assert_allclose(derivative, delta/(2*step), rtol=3e-7)
        assert derivative[0] < 0
        tied = model.evaluate({**p, key:bounds[2]}, points)
        assert int(tied.gradient_status[0, 0]) == Status.UNDEFINED_DERIVATIVE


def _manifest(profile, configuration, p, constants, selectors):
    return dict(schema_version=1, algorithm='genie::EmpiricalMECPXSec2015', configuration=configuration,
                reference_profile=profile, parameters=p, constants=constants, selectors=selectors, assets=[])


def test_reweight_uses_live_native_mecxsec_rectangle_and_undefined_tie():
    base = MEC/'empirical-reweight-xml-v2'
    fixture = json.loads((base/'fixture.json').read_text())
    witness = json.loads((base/'pilot.json').read_text())
    row, p = fixture['native'], fixture['parameters']
    constants = {key: row[key] for key in ('cluster_mass', 'recoil_mass', 'final_mass')}
    spec = _manifest('Weak stationary reweight rectangle', 'Reweight', p, constants,
                    {'XSec-Integrator': 'genie::MECXSec/Fast', 'IntegrateForReweighting': True})
    reaction = Interaction(row['probe'], Current.CC, ARGON, 'MEC', row['cluster'])
    selected = ('NSV-Q3Max',)
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='reweight_rectangle_shape', free_parameters=selected)
        assert model.measure.normalization == 'per_hit_cluster'
        assert model.measure.units == 'native_shape_weight*GeV^3'
        points = [[row['energy']]]
        value, tangent = model.jvp(p, points, [1.])
        np.testing.assert_allclose(value, witness['values'][-1]['value'], rtol=3e-8)
        np.testing.assert_allclose(tangent, witness['gradients'][-1][selected[0]], rtol=3e-7)
        edge = model.evaluate(p, [[p[selected[0]]]])
        if int(edge.value_status[0, 0]) <= Status.PHYSICAL_ZERO:
            assert int(edge.gradient_status[0, 0]) == Status.UNDEFINED_DERIVATIVE


def test_normal_nc_rate_replays_both_native_ahrens_children():
    f = json.loads((MEC/'empirical-nc-xml-v2/fixture.json').read_text())
    p = {**f['parameters']['ahrens'], **f['parameters']['empirical']}
    constants = {'hbarc': f['header']['hbarc'], 'gf': free_weak.FERMI_CONSTANT,
                 'proton_mass': free_weak.PROTON_MASS, 'neutron_mass': free_weak.NEUTRON_MASS}
    spec = _manifest('Ordinary empirical normal NC rate', 'Default', p, constants,
                     {'XSecModel-QEL-NC': 'genie::AhrensNCELPXSec/Default',
                      'XSec-Integrator': 'genie::QELXSec/Default', 'GlobalNuclearModelType': 'LocalFermiGas',
                      'IntegrateForReweighting': False})
    row = f['rows'][0]
    reaction = Interaction(row[2], Current.NC, ARGON, 'MEC', row[1])
    key = 'EmpiricalMEC-FracNCQE'
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='normal_nc_ahrens_total', free_parameters=(key,))
        assert model.measure.kind == 'total'
        assert model.measure.normalization == 'per_nucleus'
        value, tangent = model.jvp(p, [[row[3]]], [1.])
        np.testing.assert_allclose(value, f['native'][0]['value'], rtol=2e-6)
        np.testing.assert_allclose(tangent, value/p[key], rtol=1e-12)
