"""Checked common Smith–Moniz and Nieves stationary integrations."""
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from diff_xsec.core import Current, Interaction, Numerics, Target, compile_model
from diff_xsec.models import free_weak, nuclear_qel_stationary, nuclear_smith_moniz


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT/'audit/full-port-execution-2026-10-31'
CARBON = Target(1000060120, 12, 6)
FF = {'FormFactorsAlg': 'genie::LwlynSmithFFCC/Dipole',
      'ElasticFormFactorsModel': 'genie::BBA07ELFormFactorsModel/Default',
      'AxialFormFactorModel': 'genie::DipoleAxialFormFactorModel/Default'}


def test_smith_moniz_regular_q2_bin_native_measure():
    f = json.loads((AUDIT/'nuclear-smith-moniz-integrals/standalone-v1/inputs.json').read_text())
    row = f['rows'][0]
    kf, removal = 'FermiMomentumTable::Default::n@Pdg=1000060120', 'RFG-NucRemovalE@Pdg=1000060120'
    p = dict(zip(f['keys'], f['nominal']))
    p.update({kf: row['resolved_fermi_momentum'], removal: row['resolved_binding_energy']})
    spec = dict(schema_version=1, algorithm='genie::SmithMonizQELCCPXSec', configuration='Dipole',
                reference_profile='Regular native Smith–Moniz finite Q² profile', parameters=p, assets=[],
                constants=dict(zip(nuclear_smith_moniz.Constants._fields, f['constants'])),
                selectors={**FF, 'FermiMomentumTable': 'Default', 'UseParametrization': False},
                medium={k: row[k] for k in ('initial_mass', 'final_mass', 'target_mass', 'lepton_mass', 'residual_mass')},
                fermi_cell={'target_pdg': CARBON.pdg, 'species': 'n'}, removal_key=removal)
    interaction = Interaction(row['probe'], Current.CC, CARBON, 'QEL', row['hit'])
    key = 'QEL-CC-XSecScale'
    with jax.enable_x64():
        model = compile_model(spec, interaction=interaction, observable='regular_Q2_bin',
                              numerics=Numerics(order=12, relative_tolerance=3e-7), free_parameters=(key,))
        assert model.measure.normalization == 'per_nucleus'
        value, tangent = model.jvp(p, [[row['energy'], row['qlo'], row['qhi']]], [1.])
        np.testing.assert_allclose(value, row['value'], rtol=3e-7)
        np.testing.assert_allclose(tangent, value/p[key], rtol=1e-10)


@pytest.mark.parametrize('rpa', (False, True))
def test_stationary_nieves_angular_integral_uses_explicit_ordered_fermi_inputs(rpa):
    name = 'nuclear-nieves-stationary'+('-medium' if rpa else '')
    f = json.loads((AUDIT/name/'standalone-v1/inputs.json').read_text())
    row, meta = f['rows'][0], f['meta']
    p = dict(zip(f['identity']['keys'][:42], f['identity']['nominal'][:42]))
    kin = [row[k] for k in ('removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')]
    table = dict(meta.get('table_entries', {}))
    table[str(CARBON.pdg)] = [row['lindhard_kf_final'], row['lindhard_kf_initial']]
    constants = {k: meta[k] for k in ('gf', 'pion_mass', 'q2_min')}
    constants.update(radius=row['radius'], hbarc=meta.get('pauli_hbarc', .19732698040000002),
                     initial_mass=free_weak.NEUTRON_MASS, final_mass=free_weak.PROTON_MASS,
                     lepton_mass=free_weak.LEPTON_MASSES[abs(row['probe'])])
    spec = dict(schema_version=1, algorithm='genie::NievesQELCCPXSec', configuration='DipoleNoCoulomb',
                reference_profile=name, parameters=p, assets=[], constants=constants, fermi_table=table,
                stationary_state=dict(zip(nuclear_qel_stationary.State._fields, kin)),
                selectors={**FF, 'Coulomb': False, 'PrintDebugData': False, 'QvalueShifterAlg': None,
                           'RPA': rpa, 'DoPauliBlocking': rpa, 'binding_mode': 'UseNuclearModel',
                           'empty_target_model_type': 'FermiTable', 'transfer_coordinate': 'log_q2'})
    reaction = Interaction(row['probe'], Current.CC, CARBON, 'QEL', 2112)
    key = 'QEL-CC-XSecScale'
    with jax.enable_x64():
        model = compile_model(spec, interaction=reaction, observable='stationary_nieves_angular_total', free_parameters=(key,))
        value, tangent = model.jvp(p, [[row['energy']]], [1.])
        assert model.measure.normalization == 'per_nucleus'
        np.testing.assert_allclose(value, f['native'][0], rtol=3e-7)
        np.testing.assert_allclose(tangent, value/p[key], rtol=1e-10)
