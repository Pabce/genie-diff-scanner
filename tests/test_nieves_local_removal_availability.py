"""Selected constant removal preserves the qualified rule and boundary domain."""
import copy
import json
from pathlib import Path

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import pytest
from genie_diff_scanner.core.compiled import compile_model
from genie_diff_scanner.core.contracts import Current, Interaction, Target


def test_local_constant_removal_requires_refined_rule_and_positive_binding():
    root = Path(__file__).resolve().parents[1]
    source = root / 'audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/nieves-local-transfer-public-v2/manifest.json'
    assets = root.parent / 'genie-dev/config'
    if not source.is_file() or not (assets / 'FermiMomentumTables.xml').is_file():
        pytest.skip('Pinned Local owner fixture not staged')
    doc = json.loads(source.read_text())
    key = 'nuclear::RFG-NucRemovalE@Pdg=1000060120'
    def compile(spec):
        return compile_model(spec, interaction=Interaction(14, Current.CC, Target(1000060120, 12, 6), 'QEL', 2112), observable='nieves_owning_total', asset_root=assets, free_parameters=(key,))
    model = compile(doc)
    p, x = model._validate(doc['parameters'], [[1.]])
    assert key in model.amplitude_coordinates
    assert bool(model.availability_kernel(p, x, (key,))[0])
    assert not bool(model.availability_kernel(dict(p, **{key: 0.}), x, (key,))[0])
    low = copy.deepcopy(doc)
    low['rules']['fine']['momentum'] = 2
    unqualified = compile(low)
    assert key not in unqualified.amplitude_coordinates
    assert not bool(jnp.all(unqualified.availability_kernel(p, x, (key,))))
