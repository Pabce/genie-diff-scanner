"""Existing pure MK and nuclear Bosted kernels through the common contract."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Numerics, Status, Target, compile_model
from genie_diff_scanner.core.bosted_nuclear import flatten_nuclear_parameters
from genie_diff_scanner.models import bosted_christy
from genie_diff_scanner.models.bosted_christy_nuclear import SmearingTables


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'audit/full-port-execution-2026-10-31'


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64():
        yield


def test_mk_fresh_total_separates_native_spp_cut_and_owning_mk_cut():
    angular = json.loads((ROOT/'config/compiled-mk-angular-ch2.json').read_text())
    reference = json.loads((AUDIT/'weak-res/mk-total-pilot-v1/total-summary.json').read_text())
    p = dict(angular['parameters'], **{'SPPXSec:Wcut': 1.6})
    spec = dict(schema_version=1, algorithm=angular['algorithm'], configuration=angular['configuration'],
                reference_profile='Free CC fresh SPP integrand with resolved integrator Wcut', parameters=p, assets=[],
                angular_manifest=angular)
    reaction = Interaction(14, Current.CC, Target(2112, 1, 0, 'nucleon'), 'SPP', 2112, 'spp:2')
    scale = 'RES-CC-XSecScale'
    model = compile_model(spec, interaction=reaction, observable='native_fresh_total',
                          numerics=Numerics(order=16, relative_tolerance=2e-5), free_parameters=(scale,))
    assert model.measure.kind == 'total'
    assert model.measure.normalization == 'per_nucleon'
    assert 'MK-WMax' in model.inactive_parameters
    cut = model.parameter_registry[model.parameter_names.index('SPPXSec:Wcut')]
    assert cut.consumer == 'genie::SPPXSec/NoPauliBlock'
    rows = [[1.5], [.05]]
    value = model.evaluate(p, rows)
    np.testing.assert_array_equal(value.value_status, [[Status.OK, Status.PHYSICAL_ZERO]])
    np.testing.assert_allclose(value.total, [reference['native']['value'], 0.], rtol=1e-4)
    np.testing.assert_array_equal(value.total, model.evaluate(dict(p, **{'MK-WMax': 1.2}), rows).total)
    _, tangent = model.jvp(p, rows, [1.])
    np.testing.assert_allclose(tangent, value.total/p[scale], rtol=1e-10)


def test_nuclear_bosted_source_density_and_regular_integral_remain_per_nucleus():
    reaction = Interaction(11, Current.EM, Target(1000060120, 12, 6), 'RES', 2212)
    base = AUDIT/'bosted-christy'
    for profile, observable in (('nuclear-density-standalone-v1', 'd2Sigma_dW_dQ2'),
                                ('nuclear-integral-standalone-v1', 'regular_WQ2_box')):
        f = json.loads((base/profile/'inputs.json').read_text())
        row = f['groups']['a12']
        p = flatten_nuclear_parameters(f['parameters'])
        tables = dict(zip(SmearingTables._fields, [f['tables'][key] for key in ('fyp', 'xxp', 'fyd', 'avpz', 'avp2', 'fydf', 'avp2f')]))
        spec = dict(schema_version=1, algorithm='genie::BostedChristyEMPXSec', configuration='Fit',
                    reference_profile=profile, parameters=p, assets=[], tables=tables, UseMEC=True,
                    constants={'response': bosted_christy.Constants(**f['response_constants'])._asdict(), 'alpha': f['alpha'], 'free_w2_floor': 1.155})
        binned = observable == 'regular_WQ2_box'
        coordinate = ('energy', 'w_lower', 'w_upper', 'q2_lower', 'q2_upper')
        points = [[row[key] for key in coordinate]] if binned else list(zip(row['energy'], row['w'], row['q']))
        local = 'BostedChristyFitEM-Afit[0]'
        model = compile_model(spec, interaction=reaction, observable=observable,
                              numerics=Numerics(order=12, relative_tolerance=1e-7), free_parameters=(local,))
        assert model.measure.normalization == 'per_nucleus'
        assert model.measure.units == ('GeV^-2' if binned else 'GeV^-5')
        value = model.evaluate(p, points)
        np.testing.assert_allclose(value.total, row['native'], rtol=1e-10)
        if not binned:
            col = f['keys'].index('BostedChristyFitEM-Afit#0')
            expected = np.asarray(row['jacobian'])[:, col]
            np.testing.assert_allclose(model.jvp(p, points, [1.])[1], expected, rtol=2e-5, atol=1e-12)
