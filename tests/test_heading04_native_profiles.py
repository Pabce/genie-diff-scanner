"""Exercise source-backed native charts and their standalone profile contracts."""
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model, compile_sum
from genie_diff_scanner.models import res_p33
from genie_diff_scanner.parameters.catalogue_query import SourceCatalogue
from genie_diff_scanner.parameters.resolved_manifest import resolve_coordinates
from genie_diff_scanner.reference.native_charts import NATIVE_CHARTS, encode_rows, read_rows


ROOT = Path(__file__).resolve().parents[1]
CARBON = Target(1000060120, 12, 6)


def test_p33_stationary_valid_and_undefined_native_value():
    with jax.enable_x64():
        spec = dict(schema_version=1, algorithm='genie::P33PaschosLalakulichPXSec',
                    configuration='ExplicitNoLegacyChild', reference_profile='P33 diagnostic without unresolved legacy child',
                    parameters=dict(zip(res_p33.PARAMETER_KEYS, (1.16639e-5, 1.12, .84, .22853207))),
                    assets=[], constants=res_p33.Constants()._asdict(),
                    selectors={'running-gamma': 'Paschos', 'TurnOnPauliSuppr': False})
        interaction = Interaction(14, Current.CC, CARBON, 'RES', 2112, 'P33(1232)')
        p = spec['parameters']
        model = compile_model(spec, interaction=interaction, observable='d2Sigma_dW_dQ2')
        empty = compile_model(spec, interaction=interaction, observable='d2Sigma_dW_dQ2', free_parameters=())
        points = [[2.5, 1.233, .24], [3., 1.4, .30]]
        assert model.component_labels == ('P33(1232)',)
        values = model.evaluate(p, points).total
        jacobian = model.jacobian(p, points)
        np.testing.assert_allclose(jacobian[:, 0], 2*values/p['FermiConstant'], rtol=1e-12)
        # The native phase-space check accepts W below the charged-pion threshold.
        bad = [[2.5, 1.02, .1]]
        assert int(empty.evaluate(p, bad).value_status[0, 0]) == Status.UNQUALIFIED
        with pytest.raises(ValueError, match='required component'):
            empty.jacobian(p, bad)

        shape_spec = dict(schema_version=1, algorithm='genie::EmpiricalMECPXSec2015', configuration='Default',
                          reference_profile='Empirical MEC cluster-rest W/Q2 shape', assets=[],
                          parameters={'EmpiricalMEC-Mq2d': .4, 'EmpiricalMEC-Mass': 2.15,
                                      'EmpiricalMEC-Width': .05},
                          constants={'cluster_mass': 1.878, 'final_mass': .1056583745, 'alpha': 1/137.03599976})
        mec = Interaction(14, Current.CC, CARBON, 'MEC', 2000000201)
        shape = compile_model(shape_spec, interaction=mec, observable='native_W_Q2_shape')
        assert float(shape.evaluate(shape_spec['parameters'], [[2.5, 2.15, .2]]).total[0]) > 0
        assert shape.measure.normalization == 'per_hit_cluster'
        assert shape.measure.units == 'native_shape_weight'
        # Align point names so the test rejects on the physical measure alone.
        same_axes = replace(model, point_coordinates=shape.point_coordinates, numerics=shape.numerics)
        with pytest.raises(ValueError, match='units, measure'):
            compile_sum({'shape': shape, 'rate': same_axes}, required_components=['shape', 'rate'])


def test_mk_oracle_keeps_reduced_coordinates_and_auxiliary_state_distinct(tmp_path):
    family = 'genie::MKSPPPXSec2020'
    row = dict(channel=2, probe_pdg=14, energy_GeV=2.5, W_GeV=1.25, Q2_GeV2=.24,
               costheta_pi=.4, phi_pi=1.)
    assert encode_rows(family, 'kPSWQ2ctpfE', [row]) == '2 14 2.5 1.25 0.24 0.4 1.0 3\n'
    assert NATIVE_CHARTS[family, 'kPSWQ2ctpfE'].auxiliary == ('phi_pi',)
    assert NATIVE_CHARTS[family, 'kPSWQ2ctpphipfE'].auxiliary == ()
    with pytest.raises(ValueError, match='integer'):
        encode_rows(family, 'kPSWQ2ctpfE', [{**row, 'channel': 2.}])
    out = tmp_path/'observer.jsonl'
    out.write_text('{"registry": {}}\n{"value": 0.0, "valid_process": false}\n{"value": null}\n')
    _, values = read_rows(out, expected_count=2)
    assert values == [{'value': 0., 'valid_process': False}, {'value': None}]
    with pytest.raises(ValueError, match='Incomplete'):
        read_rows(out, expected_count=3)


def test_manifest_bindings_keep_winning_layer_source_default_and_read_identity():
    path = ROOT/'audit/heading-closure-2-14-18-2026-11-10/heading02-xml-catalogue/reconciled-v3/catalogue-index.json'
    catalogue = SourceCatalogue(path, root=ROOT)
    resolved = resolve_coordinates(catalogue, 'G21_11a_00_000', {
        'rate': ('genie::NormXSec/Default', 'NormScale'),
        'mass': ('genie::AhrensNCELPXSec/Default', 'QEL-Ma'),
        'coeff': ('genie::BBA07ELFormFactorsModel/Default', 'BBA07-Gep-a1'),
    })
    assert resolved['rate']['value'] == 1. and resolved['rate']['source_layer'] == 'source default'
    assert resolved['mass']['source_layer'] == 'CommonParamList/QuasiElastic'
    assert resolved['mass']['reads'] == ['src/Physics/QuasiElastic/XSection/AhrensNCELPXSec.cxx:169:3']
    assert resolved['coeff']['consumer'] == 'genie::BBA07ELFormFactorsModel/Default'
    with pytest.raises(ValueError, match='Missing continuous source reads'):
        resolve_coordinates(catalogue, 'G21_11a_00_000', {'mass': ('genie::NormXSec/Default', 'QEL-Ma')})
