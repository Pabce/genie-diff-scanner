"""Checked constant-removal MB activation for the native H3 fallback."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Status, Target, compile_model
from genie_diff_scanner.core.local_fgm import OBSERVABLE
from genie_diff_scanner.models import nuclear_general
from test_heading04_localfgm import _profile


def test_negative_service_fallback_activates_constant_removal_mb_columns():
    with jax.enable_x64():
        spec = _profile()
        species = nuclear_general.Target(3, 1, True)
        offset, source = nuclear_general.resolve_removal_energy({}, species)
        assert offset < 0.
        reaction = Interaction(14, Current.CC, Target(1000010030, 3, 1), 'QEL', 2112)
        old_key = spec['removal_key']
        p = {name: value for name, value in spec['parameters'].items() if name != old_key}
        p.update({'LFG-MomentumMax': .1005, 'LFG-MomentumCutOff': .09037,
                  'SRC-Ermv-C': .120, 'SRC-Ermv-sigma': .100})
        spec['reference_profile'] = 'H3 νμ constant source-removal fallback with retained MB'
        spec['parameters'] = p
        spec['removal_key'] = None
        spec['removal_candidates'] = []
        spec['medium'].update(nucleus_mass=2.8089211, remnant_mass=1.8756129, isobar_mass=2.8083915,
                              local_hbarc=.1973269804, pauli_hbarc=.1973269804)
        spec['selectors'].update(nbins=100, momentum_dependent=False, force_positive=False,
                                 use_maxwell_boltzmann=True, momentum_partition='native-bins')
        spec['coarse_rule'].update(momentum=32, angular=64)
        spec['fine_rule'].update(momentum=48, angular=80)
        spec['mb_orders'] = (24, 32)
        selected = ('SRC-Ermv-C', 'SRC-Ermv-sigma')
        model = compile_model(spec, interaction=reaction, observable=OBSERVABLE, free_parameters=selected)
        assert model.removal_source == source and model.removal_key is None
        assert model.inactive_parameters == ()
        assert all(not leaf.key.startswith('RFG-NucRemovalE') for leaf in model.parameter_registry)
        points = [[12.]]
        result = model.evaluate(p, points)
        assert int(result.value_status[0, 0]) == Status.OK, (result.values, result.errors)
        assert int(result.gradient_status[0, 0]) == Status.UNQUALIFIED
        columns = np.asarray(model.jacobian(p, points)[0])
        assert np.all(np.isfinite(columns)) and np.all(columns != 0.)
        value = float(result.total[0])
        for index, key in enumerate(selected):
            for step in (5e-5, 2e-5):
                a = float(model.evaluate({**p, key: p[key]-step}, points).total[0])
                b = float(model.evaluate({**p, key: p[key]+step}, points).total[0])
                fd = (b-a) / ((p[key]+step)-(p[key]-step))
                assert abs(fd-columns[index])*max(abs(p[key]), .1) / abs(value) < 5e-5

        # SRC=0 lifts the constructor's positive-sigma check. The negative
        # fallback still invokes the replacement sampler, whose sigma must
        # define an accepted law on the proposal interval.
        bad = {**p, 'SRC-Fraction': 0., 'SRC-Ermv-sigma': 0.}
        assert int(model.evaluate(bad, points).value_status[0, 0]) == Status.INVALID_INPUT
        empty = replace(model, free_parameters=())
        with pytest.raises(ValueError, match='required LocalFGM prediction'):
            empty.jacobian(bad, points)
