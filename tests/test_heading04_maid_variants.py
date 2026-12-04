"""Common native MAID RS-source, RS width and fallback contracts."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Target, compile_model
from genie_diff_scanner.models import maid_xsec


BASE = Path(__file__).resolve().parents[1]/'audit/full-port-execution-2026-10-31/maid'


@pytest.mark.parametrize(('profile', 'directory', 'fallback'), [
    ('DirectAS-RSOriginal', 'rs-density-pilot-v1', False),
    ('DirectAS-RSOriginal-RSOriginalBW', 'rsbw-pilot-v3', False),
    ('UseRSFallback', 'nuclear-pilot-v1', True),
])
def test_maid_resolved_variant_uses_actual_provider_and_native_rate(profile, directory, fallback):
    f = json.loads((BASE/directory/(profile+'-fixture.json')).read_text())
    metadata = f['native'][0]
    offset = int(fallback)
    for i, row in enumerate(f['rows']):
        native = f['native'][i+1]
        if (row[offset:offset+2] == [2212, 11] and native['value'] > 0
                and ((not native['provider_valid'] and native['fallback_value'] > 0) if fallback else row[2] == 'P33(1232)')):
            break
    else:
        raise AssertionError('Missing retained regular provider witness')
    resonance = row[offset+2]
    native_provider = metadata['proton']
    rs_width = 'RSOriginalBW' in profile
    q_convention = native_provider.get('q_convention', 'RSLab')
    p = dict(metadata['parameters'])
    names = tuple(f'{key}@{resonance}' for key in ('Mass', 'Width', 'PiBR', 'TwoPiBR', 'EtaBR', 'Xr'))
    p.update(zip(names, metadata['resonances'][resonance]['parameters']))
    provider_fit = {}
    if fallback:
        fit = native_provider['fits'].get(resonance)
        assert resonance != 'P33(1232)'
        has = fit['has'] if fit else (False, False, False)
        groups = []
        for amp, enabled, coeff in zip(('A12', 'A32', 'S12'), has,
                                       fit['coefficients'] if fit else ((0.,)*5,)*3):
            group = tuple(f'helicity:MAID2007-{amp}@{resonance}-{key}' for key in
                          ('A0', 'Alpha', 'A2', 'A4', 'Beta')) if enabled else ()
            groups.append(group)
            p.update(zip(group, coeff))
        provider_fit['provider_fit'] = {'has': has, 'keys': groups}
        p.update({f'fallback:{k}': v for k, v in metadata['fallback']['parameters'].items()})
    else:
        rs_params = native_provider.get('rs_parameters', native_provider['parameters'])
        p.update({f'helicity:{k}': v for k, v in rs_params.items()})
    if rs_width:
        p.update(metadata['width_parameters'])
    c = {k: metadata[k] for k in maid_xsec.Constants._fields}
    c['lepton_mass'] = native['lepton_mass']
    if rs_width or fallback:
        c['neutral_pion_mass'] = metadata['fallback']['constants']['neutral_pion_mass'] if fallback else metadata['neutral_pion_mass']
    selector = {'HelicityAmplAlg': 'genie::MAIDHelicityAmplModelEMp/'+('Default' if fallback else 'RSOriginal'),
                'AmplitudeSource': native_provider['amplitude_source'], 'RSQConvention': q_convention,
                'UseRSFallbackForMissingResonances': fallback, 'ApplyRSNativeWCut': rs_width,
                'assume_free_nucleon': not fallback, 'BreitWignerMode': 'RSOriginal' if rs_width else 'MAIDW2'}
    if fallback:
        selector['RSFallbackXSecAlg'] = 'genie::ReinSehgalRESPXSec/EM-NoPauliBlock'
    spec = dict(schema_version=1, algorithm='genie::MAIDRESPXSec', configuration=profile,
                reference_profile='Named native retained MAID provider', parameters=p, assets=[],
                constants=c, selectors=selector, resonance_keys=names, **provider_fit)
    target = Target(row[0], row[0]//10%1000, row[0]//10000%1000) if fallback else Target(2212, 1, 1, 'nucleon')
    reaction = Interaction(11, Current.EM, target, 'RES', 2212, resonance)
    key = 'fallback:RES-EM-XSecScale' if fallback else 'RES-EM-XSecScale'
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='d2Sigma_dW_dQ2', free_parameters=(key,))
        value, derivative = model.jvp(p, [row[-3:]], [1.])
        np.testing.assert_allclose(value, native['value'], rtol=2e-11)
        np.testing.assert_allclose(derivative, value/p[key], rtol=1e-10)
