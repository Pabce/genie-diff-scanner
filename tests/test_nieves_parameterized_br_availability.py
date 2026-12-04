"""Parameterized BR generation and independent Lindhard table ownership."""
import copy
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Target
from genie_diff_scanner.core.nuclear_input import resolve_nuclear
from genie_diff_scanner.models import nuclear_general, nuclear_map, nuclear_measure


@pytest.fixture
def profile():
    root = Path(__file__).resolve().parents[1]
    source = root/'audit/heading-closure-6-7-8-2026-11-15/heading06-general-nuclear/nieves-br-parameterized-v3/manifest.json'
    assets = root.parent/'genie-dev/config'
    if not source.is_file() or not (assets/'FermiMomentumTables.xml').is_file():
        pytest.skip('Pinned parameterized BR fixture not staged')
    return json.loads(source.read_text()), assets


def compile(spec, assets, selected):
    return compile_model(spec, interaction=Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112),
                         observable='nieves_owning_total',asset_root=assets,free_parameters=selected)


def test_parameterized_owner_retains_topology_and_fermi_rule_gates(profile):
    spec, assets = profile
    selected = ('nuclear::MomentumMax','nuclear::RFG-MomentumCutOff','KF::n','KF::p')
    model = compile(spec,assets,selected)
    p,x = model._validate(spec['parameters'],[[.8]])
    assert model.free_parameters == selected
    assert bool(model.availability_kernel(p,x,selected)[0])
    assert not bool(model.boundary_kernel(p,x,selected))
    # Crossing an integer histogram count remains a generation-law boundary.
    assert bool(model.boundary_kernel(dict(p,**{'nuclear::MomentumMax':1.001}),x,(selected[0],)))
    low = copy.deepcopy(spec)
    low['rules']['fine']['momentum'] = 6
    unrefined = compile(low,assets,('KF::n',))
    assert not bool(np.all(unrefined.availability_kernel(p,x,('KF::n',))))


def test_unused_generation_table_alias_preserves_law_and_independent_lindhard(profile):
    spec, assets = profile
    alias = copy.deepcopy(spec)
    graph = alias['nuclear_inputs']
    graph['fermi_tables']['Default'] = copy.deepcopy(graph['fermi_tables']['SuSA'])
    graph['integral']['registry']['FermiMomentumTable'] = 'Default'
    selected = ('nuclear::MomentumMax','KF::n','KF::p')
    original = compile(spec,assets,selected)
    changed = compile(alias,assets,selected)
    p,x = changed._validate(alias['parameters'],[[.8]])
    assert bool(changed.availability_kernel(p,x,selected)[0])
    assert changed.free_parameters == original.free_parameters
    target = nuclear_general.Target(12,6,True)
    laws = []
    for document in (spec,alias):
        resolved = resolve_nuclear(document['nuclear_inputs'],target=target,base_dir=assets)
        child = resolved.rebind(p)
        tables = resolved.rebind_tables(p)
        generator = tables[resolved.table_name]
        kf,_ = nuclear_map.fermi_momenta(child,0.,generator)
        assert float(kf) == float(nuclear_general.parameterized_fermi_momentum(target))
        assert float(kf) != p['KF::n']
        assert float(child.parameters.removal) != .02
        assert all(field.table=='SuSA' for field in resolved.table_fields)
        laws.append(nuclear_measure.conditional_rule(child,0.,mass=document['constants']['initial_mass'],
                                                     table=generator,order=2))
    for a,b in zip(laws[0],laws[1],strict=True):
        np.testing.assert_array_equal(a,b)


def test_parameterized_derived_removal_cannot_be_bound_as_live_xml(profile):
    spec, assets = profile
    key = 'nuclear::RFG-NucRemovalE@Pdg=1000060120'
    spec['nuclear_inputs']['integral']['bindings']['RFG-NucRemovalE@Pdg=1000060120'] = key
    spec['parameters'][key] = .02
    with pytest.raises(ValueError):
        compile(spec,assets,(key,))
