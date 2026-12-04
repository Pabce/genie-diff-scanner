"""Native LocalFGM configuration checks before inactive sampling choices."""

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Numerics, Status, Target, compile_model
from genie_diff_scanner.core.local_fgm import OBSERVABLE
from genie_diff_scanner.models import nuclear_general
from test_heading04_localfgm import _profile


def test_removal_fallback_and_unused_mb_configuration_match_native_contract():
    with jax.enable_x64():
        spec = _profile()
        reaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112)
        numerics = Numerics(order=12, relative_tolerance=.1)
        rows = [[12.]]

        def compile_profile(profile):
            return compile_model(profile, interaction=reaction, observable=OBSERVABLE,
                                 numerics=numerics, free_parameters=())

        named = spec['removal_key']
        # This is the selected source value only when no same-charge key exists.
        offset = nuclear_general.binding_energy_per_nucleon(nuclear_general.Target(12, 6, True))
        p = {**spec['parameters'], named: offset, 'SRC-Ermv-C': .120, 'SRC-Ermv-sigma': .100}
        actual = compile_profile({**spec, 'parameters': p})
        fallback_parameters = {k: v for k, v in p.items() if k != named}
        fallback = compile_profile({**spec, 'parameters': fallback_parameters,
                                    'removal_key': None, 'removal_candidates': []})
        assert actual.removal_source == named
        assert fallback.removal_key is None
        assert fallback.removal_source == 'NuclearUtils::BindEnergyPerNucleon'
        assert all(not leaf.key.startswith('RFG-NucRemovalE') for leaf in fallback.parameter_registry)
        assert set(fallback.inactive_parameters) == {'SRC-Ermv-C', 'SRC-Ermv-sigma'}
        expected = actual.evaluate(p, rows)
        assert int(expected.value_status[0, 0]) == Status.OK
        np.testing.assert_allclose(fallback.evaluate(fallback_parameters, rows).total, expected.total,
                                   rtol=4 * np.finfo(np.float64).eps, atol=0.)

        invalid = {**fallback_parameters, 'SRC-Ermv-sigma': 0.}
        prediction = fallback.evaluate(invalid, rows)
        assert int(prediction.value_status[0, 0]) == Status.INVALID_INPUT
        assert int(prediction.gradient_status[0, 0]) == Status.INVALID_INPUT
        for operator, args in ((fallback.jacobian, ()), (fallback.jvp, ([],)), (fallback.vjp, ([1.],))):
            with pytest.raises(ValueError, match='required LocalFGM prediction'):
                operator(invalid, rows, *args)

        no_src = {**fallback_parameters, 'SRC-Fraction': 0.}
        zero_sigma = {**no_src, 'SRC-Ermv-sigma': 0.}
        assert int(fallback.evaluate(zero_sigma, rows).value_status[0, 0]) == Status.OK
        np.testing.assert_array_equal(fallback.evaluate(zero_sigma, rows).total,
                                      fallback.evaluate(no_src, rows).total)
