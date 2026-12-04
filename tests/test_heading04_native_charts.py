"""Check typed observer row encodings and literal output contracts."""
from pathlib import Path

import pytest

from genie_diff_scanner.reference.native_charts import NATIVE_CHARTS, encode_rows, read_rows


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'audit/heading-closure-3-4-5-2026-11-12/heading04-standalone'


def test_native_held_com_and_nieves_mec_coordinates_keep_auxiliary_state():
    state = dict(probe_pdg=14, A=12, Z=6, energy_GeV=.8, px_GeV=.2, py_GeV=0., pz_GeV=-.1,
                 removal_GeV=.02, radius_fm=1.3, costheta_star=.2, phi_star_rad=.7,
                 binding_mode='UseNuclearModel')
    key = ('genie::LwlynSmithQELCCPXSec', 'kPSQELEvGen')
    assert encode_rows(*key, [state]).strip() == '14 12 6 0.8 0.2 0.0 -0.1 0.02 1.3 0.2 0.7 UseNuclearModel'
    with pytest.raises(ValueError, match='supported native string selector'):
        encode_rows(*key, [{**state, 'binding_mode': 'unknown'}])
    key = ('genie::NievesSimoVacasMECPXSec2016', 'converted_q0_q3_request')
    row = dict(target_pdg=1000060120, probe_pdg=14, current='CC', channel='pn', energy_GeV=1.,
               q0_GeV=.2, q3_GeV=.45, weight=1.)
    assert encode_rows(*key, [row]).strip() == '1000060120 14 CC pn 1.0 0.2 0.45 1.0 1'
    assert NATIVE_CHARTS[key].source_status == 'native_conversion'
    assert NATIVE_CHARTS[key].units == 'GeV^-3'
    assert 'separate q0/q3 Jacobian' in NATIVE_CHARTS[key].contract


def test_native_direct_dis_quark_observer_receipt_preserves_sea_and_native_predicates():
    rows = (AUDIT/'native-dis/points.tsv').read_text().splitlines()
    assert [line.split()[7:9] for line in rows] == [['1', '0'], ['1', '1']]
    header, points = read_rows(AUDIT/'native-dis/native.jsonl', expected_count=2)
    assert header['loaded_images']
    assert all(p['valid_process'] and p['valid_kinematics'] and p['value'] > 0. for p in points)


def test_native_total_and_weight_charts_do_not_invent_differential_units():
    rows = [dict(hit_pdg=2212, probe_pdg=14, energy_GeV=1.)]
    key = ('genie::AhrensNCELPXSec', 'total')
    assert encode_rows(*key, rows).strip() == '2212 14 1.0 0 1'
    assert NATIVE_CHARTS[key].coordinates == ()
    weight = NATIVE_CHARTS['genie::EmpiricalMECPXSec2015', 'kPSTlctl']
    assert weight.normalization == 'per_hit_cluster' and weight.units == 'native_shape_weight'
