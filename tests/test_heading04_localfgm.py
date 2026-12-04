"""Exercise the common LocalFGM bridge on its bounded high-energy branch."""
from pathlib import Path
import json

import jax
import numpy as np
import pytest

from genie_diff_scanner.core import Current, Interaction, Numerics, Status, Target, compile_model, compile_sum
from genie_diff_scanner.core.local_fgm import OBSERVABLE


ROOT = Path(__file__).resolve().parents[1]


def _profile():
    source = ROOT/'audit/full-port-execution-2026-10-31/nuclear-qel-local/standalone-v1/fixture.json'
    fixture = json.loads(source.read_text())
    c = fixture['medium']
    removal = 'RFG-NucRemovalE@Pdg=1000060120'
    p = {**fixture['parameters'], 'LFG-MomentumMax': 1.0005, 'LFG-MomentumCutOff': .70037,
         'SRC-Fraction': .2, 'NUCL-R0': 1.4, removal: .0317, 'IntegralNuclearInfluenceCutoffEnergy': 10.}
    axes = ('radial', 'momentum', 'orientation', 'angular', 'phi')
    return dict(schema_version=1, algorithm='genie::LwlynSmithQELCCPXSec', configuration='Dipole',
                reference_profile='Bounded high-energy LocalFGM common interface pilot', parameters=p, assets=[],
                medium=dict(zip(('nucleus_mass', 'remnant_mass', 'isobar_mass', 'local_hbarc', 'pauli_hbarc'), c)),
                removal_key=removal, removal_candidates=[removal], coarse_rule=dict(zip(axes, (2, 6, 2, 12, 2))),
                fine_rule=dict(zip(axes, (2, 12, 2, 24, 2))),
                selectors={'XSec-Integrator': 'genie::NewQELXSec/Default', 'NuclearModel': 'genie::LocalFGM/Default',
                           'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
                           'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
                           'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default',
                           'average_over_nucleons': True, 'nbins': 1000, 'vertex_method': 'density',
                           'momentum_dependent': True, 'force_positive': True, 'use_maxwell_boltzmann': False,
                           'binding_mode': 'UseNuclearModel', 'do_pauli': True, 'momentum_partition': 'support'})


def test_localfgm_common_high_energy_check_and_actual_invalid_required_value():
    with jax.enable_x64():
        spec = _profile()
        interaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112)
        p = spec['parameters']
        model = compile_model(spec, interaction=interaction, observable=OBSERVABLE,
                              numerics=Numerics(order=12, relative_tolerance=.1), free_parameters=('NUCL-R0',))
        points = [[12.]]
        value = model.evaluate(p, points)
        assert int(value.value_status[0, 0]) == Status.OK
        assert int(value.gradient_status[0, 0]) == Status.UNQUALIFIED
        assert float(value.total[0]) > 0.
        combined = compile_sum({'local_qel': model}, required_components=('local_qel',))
        bound = {('local_qel', key): item for key, item in p.items()}
        np.testing.assert_array_equal(combined.jacobian(bound, points), [[0.]])
        np.testing.assert_array_equal(combined.jvp(bound, points, [1.])[1], [0.])
        np.testing.assert_array_equal(combined.vjp(bound, points, [1.])[1], [0.])
        empty = compile_sum({'local_qel': model}, required_components=('local_qel',), free_parameters=())
        assert empty.jacobian(bound, points).shape == (1, 0)
        invalid = [[-1.]]
        assert int(empty.evaluate(bound, invalid).value_status[0, 0]) == Status.INVALID_INPUT
        for operator, args in [(empty.jacobian, ()), (empty.jvp, ([],)), (empty.vjp, ([1.],))]:
            with pytest.raises(ValueError, match='required component'):
                operator(bound, invalid, *args)


def test_localfgm_native_first_a_and_active_mb_manifest_selection():
    with jax.enable_x64():
        spec = _profile()
        reaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112)
        isotope = spec['removal_key']
        earlier = 'RFG-NucRemovalE@Pdg=1000060110'
        spec['removal_candidates'] = [isotope, earlier]
        with pytest.raises(ValueError, match='first actual same-charge'):
            compile_model(spec, interaction=reaction, observable=OBSERVABLE, free_parameters=())
        spec['removal_key'] = earlier
        spec['parameters'][earlier] = spec['parameters'].pop(isotope)
        spec['parameters'].update({'SRC-Ermv-C': .120, 'SRC-Ermv-sigma': .100})
        spec['selectors']['use_maxwell_boltzmann'] = True
        inactive = compile_model(spec, interaction=reaction, observable=OBSERVABLE, free_parameters=())
        assert set(inactive.inactive_parameters) == {'SRC-Ermv-C', 'SRC-Ermv-sigma'}
        spec['selectors']['force_positive'] = False
        active = compile_model(spec, interaction=reaction, observable=OBSERVABLE,
                               free_parameters=('SRC-Ermv-C', 'SRC-Ermv-sigma'))
        registry = dict(zip(active.parameter_names, active.parameter_registry, strict=True))
        assert active.removal_key == earlier
        assert active.inactive_parameters == ()
        assert all(registry[key].consumer == 'genie::LocalFGM/Default' for key in active.free_parameters)


def test_localfgm_negative_raw_removal_clamps_and_zero_tie_is_selected():
    with jax.enable_x64():
        spec = _profile()
        reaction = Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112)
        key = spec['removal_key']
        p = spec['parameters']
        numerics = Numerics(order=12, relative_tolerance=.1)
        model = compile_model(spec, interaction=reaction, observable=OBSERVABLE, numerics=numerics, free_parameters=(key,))
        rows = [[12.]]
        clipped = {**p, key: -.001}
        edge = {**p, key: 0.}
        np.testing.assert_array_equal(model.evaluate(clipped, rows).total, model.evaluate(edge, rows).total)
        np.testing.assert_array_equal(model.jacobian(clipped, rows), [[0.]])
        assert int(model.evaluate(edge, rows).gradient_status[0, 0]) == Status.UNDEFINED_DERIVATIVE
        with pytest.raises(ValueError, match='required component'):
            model.jvp(edge, rows, [1.])
