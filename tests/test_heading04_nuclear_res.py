"""Stationary native nuclear RES measures and independent Pauli controls."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Target, compile_model


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/'audit/full-port-execution-2026-10-31/weak-res'
CARBON = Target(1000060120, 12, 6)


@pytest.mark.parametrize('index', range(4))
def test_stationary_nuclear_res_uses_native_selected_density(index):
    f = json.loads((RES/'nuclear-density-standalone-v1/inputs.json').read_text())['cases'][index]
    a, z, hit, probe, _, resonance, energy, w, q, cosine, phi, dimension, _ = f['row']
    family, current = f['spec']['family'], Current(f['current'])
    point_file = ('weak-res-rs-density-nc' if family == 'RS' else
                  'weak-res-brs-density-cc' if family == 'BSKLN' else 'compiled-mk-angular-ch2')
    elementary = json.loads((ROOT/f'config/{point_file}.json').read_text())
    elementary['parameters'] = {**elementary['parameters'], **f['parameters']}
    if family == 'RS':
        elementary['providers']['helicity'] = 'genie::RSHelicityAmplModelNCp/Default'
        elementary['interaction'] = {'hit': hit, 'probe': probe, 'current': current.value}
        elementary['resonance'] = resonance
    p = dict(elementary['parameters'])
    needs_table = dimension != 4
    table = f['table'] if needs_table else {}
    if needs_table:
        species = 'p' if hit == 2212 else 'n'
        p[f'FermiMomentumTable::SuSA::{species}@Pdg={CARBON.pdg}'] = table[str(CARBON.pdg)][hit == 2112]
    spec = dict(schema_version=1, algorithm=elementary['algorithm'], configuration='WithPauliBlock',
                reference_profile='Retained stationary nuclear source measure', parameters=p, assets=[],
                nuclear_profile={'UsePauliBlockingForRES': True, 'UseParametrization': False,
                                 'FermiMomentumTable': 'SuSA' if needs_table else None, 'table': table},
                stationary_child_manifest=elementary)
    mk = family == 'MK'
    reaction = Interaction(probe, current, CARBON, 'SPP' if mk else 'RES', hit,
                           f'spp:{resonance}' if mk else f'resonance:{elementary["resonance"]}')
    observable = {2: 'd2Sigma_dW_dQ2', 3: 'd3Sigma_dW_dQ2_dcostheta_pi',
                  4: 'd4Sigma_dW_dQ2_dcostheta_pi_dphi_pi'}[dimension]
    rows = [[energy, w, q, cosine, phi][:dimension+1]]
    scale = f'RES-{current.value}-XSecScale'
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable=observable, free_parameters=(scale,))
        assert model.measure.normalization == 'per_nucleus'
        value, tangent = model.jvp(p, rows, [1.])
        np.testing.assert_allclose(value, f['native'], rtol=1e-9)
        np.testing.assert_allclose(tangent, value/p[scale], rtol=1e-10)
