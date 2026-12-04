"""Named stationary MAID variants with distinct coefficient consumers."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.models import maid_xsec


ROOT = Path(__file__).resolve().parents[1]
MAID = ROOT/'audit/full-port-execution-2026-10-31/maid'
RESONANCE = 'S11(1535)'


@pytest.mark.parametrize('nuclear', (False, True))
def test_maid_named_generic_fit_and_moving_provider_availability(nuclear):
    configuration = 'Default' if nuclear else 'DirectAS-MAID2008'
    path = 'nuclear-pilot-v1/Default-fixture.json' if nuclear else 'density-pilot-v2/DirectAS-MAID2008-fixture.json'
    f = json.loads((MAID/path).read_text())
    metadata = f['native'][0]
    offset = int(nuclear)
    index, row = next((i, row) for i, row in enumerate(f['rows']) if row[offset:offset+3] == [2212, 11, RESONANCE]
                      and f['native'][i+1]['value'] > 0.)
    native = f['native'][index+1]
    profile = metadata['proton']
    p = dict(metadata['parameters'])
    names = tuple(f'{key}@{RESONANCE}' for key in ('Mass', 'Width', 'PiBR', 'TwoPiBR', 'EtaBR', 'Xr'))
    p.update(zip(names, metadata['resonances'][RESONANCE]['parameters']))
    fit = profile['fits'][RESONANCE]
    groups = []
    for amp, enabled, row_values in zip(('A12', 'A32', 'S12'), fit['has'], fit['coefficients']):
        group = tuple(f"helicity:{profile['amplitude_source']}-{amp}@{RESONANCE}-{suffix}"
                      for suffix in ('A0', 'Alpha', 'A2', 'A4', 'Beta')) if enabled else ()
        groups.append(group)
        p.update(zip(group, row_values))
    constants = {key: metadata[key] for key in maid_xsec.Constants._fields}
    constants['lepton_mass'] = native['lepton_mass']
    provider_config = 'Default' if nuclear else 'MAID2008'
    spec = dict(schema_version=1, algorithm='genie::MAIDRESPXSec', configuration=configuration,
                reference_profile='Named ordinary generic MAID coefficient fit', parameters=p, assets=[],
                constants=constants, resonance_keys=names, provider_fit={'has': fit['has'], 'keys': groups},
                selectors={'HelicityAmplAlg': 'genie::MAIDHelicityAmplModelEMp/'+provider_config,
                           'AmplitudeSource': profile['amplitude_source'], 'UseRSFallbackForMissingResonances': False,
                           'ApplyRSNativeWCut': False, 'assume_free_nucleon': not nuclear, 'BreitWignerMode': 'MAIDW2'})
    target = Target(row[0], row[0]//10%1000, row[0]//10000%1000) if nuclear else Target(2212, 1, 1, 'nucleon')
    reaction = Interaction(11, Current.EM, target, 'RES', 2212, RESONANCE)
    points = [row[-3:]]
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='d2Sigma_dW_dQ2', free_parameters=(groups[0][1],))
        assert model.measure.normalization == ('per_nucleus' if nuclear else 'per_nucleon')
        np.testing.assert_allclose(model.evaluate(p, points).total, native['value'], rtol=2e-11)
        jac = model.jacobian(p, points)
        assert np.any(jac != 0)
        np.testing.assert_allclose(model.vjp(p, points, [.7])[1], [.7*jac[0, 0]], rtol=1e-12)
        unavailable = {**p, **{key: 0. for group in groups for key in group[1:]}}
        zero = model.evaluate(unavailable, points)
        assert int(zero.value_status[0, 0]) == Status.PHYSICAL_ZERO
        assert int(zero.gradient_status[0, 0]) == Status.UNDEFINED_DERIVATIVE
        with pytest.raises(ValueError, match='Derivative unavailable'):
            model.jvp(unavailable, points, [1.])
