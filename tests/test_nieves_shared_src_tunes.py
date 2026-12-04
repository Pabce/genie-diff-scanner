"""Installed C12 total for the resolved 0.12 SRC tunes."""
import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Target, compile_model

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('tune', ['AR23_20i_00_000', 'G24_20i_00_000'])
def test_literal_source_tune(tune):
    fraction, cutoff, scale = 'nuclear::SRC-Fraction', 'nuclear::LFG-MomentumCutOff', 'CoulombScale'
    parameters = {fraction: .12, cutoff: .7, scale: 1.}
    spec = dict(schema_version=1, algorithm='genie::NievesQELCCPXSec', configuration='ZExp',
                reference_profile=tune + '/C12/numu-CC/1GeV/ZExp/ForcePositive/RPA+Coulomb',
                generated_g24_source_rule=True, generated_g24_literal_coulomb_scale=True,
                generated_g24_literal_coulomb_source_mix=True, parameters=parameters)
    interaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112)
    model = compile_model(spec, interaction=interaction, observable='nieves_owning_total',
                          free_parameters=(fraction, cutoff, scale))
    points = [[1.]]
    native_low, native_high = 1.2885130806525098e-10, 1.2888324947445356e-10
    rate = (native_high + native_low) / 2
    for value, expected in ((.99, native_low), (1.01, native_high)):
        np.testing.assert_allclose(model.evaluate({**parameters, scale: value}, points).total,
                                   expected, rtol=3e-6, atol=0)
    columns = np.asarray(model.jacobian(parameters, points)).reshape(3)
    np.testing.assert_allclose(columns[2], (native_high - native_low) / .02, rtol=0, atol=3e-6 * rate)
    with pytest.raises(ValueError):
        model.evaluate({**parameters, fraction: .151364}, points)
