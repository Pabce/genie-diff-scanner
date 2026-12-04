"""PDG asset lookup for the heavy Smith–Moniz residual and signed lepton."""
import hashlib

import pytest

from genie_diff_scanner.core import Current, Interaction, Target
from genie_diff_scanner.core.smith_moniz import _resolve_masses


def test_smith_moniz_asset_checks_residual_even_for_point_density(tmp_path):
    target = Target(1000060120, 12, 6)
    interaction = Interaction(-14, Current.CC, target, 'QEL', 2212)
    rows = [('p', 2212, .938), ('n', 2112, .939), ('mu-', 13, .105), ('C12', target.pdg, 11.17)]
    data = ''.join(f'{i} {name} {pdg} 1 100 Particle 0 {mass} 0 -100 -1 -100 -1 -1 0\n'
                   for i, (name, pdg, mass) in enumerate(rows, 1))
    data += '5 mu+ -13 3 0\n'
    filename = tmp_path/'particles.txt'

    def manifest(contents):
        filename.write_text(contents)
        asset = {'path': filename.name, 'sha256': hashlib.sha256(filename.read_bytes()).hexdigest()}
        return {'assets': {'pdg_table': asset}, 'medium': {}}

    fields = ('initial_mass', 'final_mass', 'lepton_mass', 'target_mass')
    with pytest.raises(ValueError, match='residual_mass for PDG 1000050110'):
        _resolve_masses(manifest(data), interaction, 'medium', fields, tmp_path)
    spec = manifest(data + '6 B11 1000050110 1 100 Ion 15 10.25 0 -100 -1 -100 -1 -1 0\n')
    assert _resolve_masses(spec, interaction, 'medium', fields, tmp_path) == {
        'initial_mass': .938, 'final_mass': .939, 'lepton_mass': .105, 'target_mass': 11.17}
    with pytest.raises(ValueError, match='conflict'):
        _resolve_masses(dict(spec, medium={'initial_mass': .8}), interaction, 'medium', fields, tmp_path)
