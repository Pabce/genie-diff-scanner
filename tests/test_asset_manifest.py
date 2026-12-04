"""Portable assets must reject stale constructions and diagnostic substitution."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import pytest
from genie_diff_scanner.assets.manifest import AssetManifest, AssetRecord, ConstructionInput, AssetConstructionChanged


def fixture_manifest(tmp_path, *, role='nominal', inputs=()):
    payload = b'0.1 0.2\n0.2 0.3\n'
    (tmp_path/'table.dat').write_bytes(payload)
    row = AssetRecord('table', 'supplied', 'table.dat', hashlib.sha256(payload).hexdigest(),
                      len(payload), role, 'test.table', 'strict', 'test-source-contract', inputs)
    return AssetManifest((row,)), payload


def test_portable_roots_and_immutable_payload(tmp_path, monkeypatch):
    manifest, payload = fixture_manifest(tmp_path)
    monkeypatch.setenv('GENIE', '/does/not/exist')
    restored = AssetManifest.from_dict(manifest.to_dict())
    assert restored.sha256 == manifest.sha256
    verified = restored.read_verified({'supplied': tmp_path})
    (tmp_path/'table.dat').write_text('changed')
    assert verified[0].payload == payload
    with pytest.raises(ValueError, match='identity mismatch'):
        restored.read_verified({'supplied': tmp_path})
    with pytest.raises(FrozenInstanceError):
        restored.records = ()


def test_constructor_identity_is_consumer_qualified(tmp_path):
    parameter = ConstructionInput.from_value('genie::HEDISPXSec/Default', 'MassW', 80.385)
    manifest, _ = fixture_manifest(tmp_path, inputs=(parameter,))
    correct = {parameter.identity: 80.385}
    assert manifest.read_verified({'supplied': tmp_path}, construction_state=correct)
    for state in ({}, {('other/Default', 'MassW'): 80.385}, {parameter.identity: 80.4}):
        with pytest.raises(AssetConstructionChanged):
            manifest.read_verified({'supplied': tmp_path}, construction_state=state)
    with pytest.raises(AssetConstructionChanged, match='Live asset construction'):
        manifest.read_verified({'supplied': tmp_path}, construction_state=correct,
                               varied_parameters=[parameter.identity])
    assert manifest.read_verified({'supplied': tmp_path}, construction_state=correct,
                                  varied_parameters=[('other/Default', 'MassW')])
    with pytest.raises(ValueError, match='consumer, key'):
        manifest.read_verified({'supplied': tmp_path}, construction_state=correct,
                               varied_parameters=['MassW'])
    with pytest.raises(ValueError, match='consumer, key'):
        manifest.read_verified({'supplied': tmp_path}, construction_state={'MassW':80.385})


def test_diagnostic_assets_require_explicit_use(tmp_path):
    manifest, _ = fixture_manifest(tmp_path, role='diagnostic')
    with pytest.raises(ValueError, match='Diagnostic'):
        manifest.read_verified({'supplied': tmp_path})
    assert manifest.read_verified({'supplied': tmp_path}, allow_diagnostic=True)


def test_no_ambient_root_or_path_escape(tmp_path):
    manifest, _ = fixture_manifest(tmp_path)
    with pytest.raises(ValueError, match='Explicit asset root'):
        manifest.read_verified({})
    for path in ('/table.dat', '../table.dat', './table.dat', 'a/../table.dat'):
        with pytest.raises(ValueError, match='relative POSIX'):
            replace(manifest.records[0], path=path)
    nested = tmp_path/'nested'; nested.mkdir()
    (nested/'table.dat').symlink_to(tmp_path/'table.dat')
    with pytest.raises(ValueError, match='escapes'):
        manifest.read_verified({'supplied': nested})


def test_no_mutable_or_nonfinite_constructor_inputs(tmp_path):
    manifest, _ = fixture_manifest(tmp_path)
    with pytest.raises(TypeError, match='immutable'):
        replace(manifest.records[0], construction_inputs=[])
    with pytest.raises(ValueError):
        ConstructionInput.from_value('consumer', 'key', float('nan'))
    p = ConstructionInput.from_value('consumer', 'key', 1.)
    with pytest.raises(ValueError, match='Duplicate consumer'):
        replace(manifest.records[0], construction_inputs=(p, p))


@pytest.mark.parametrize('bad_inputs', [{}, '', (), None])
def test_schema_never_discards_nonlist_constructor_inputs(tmp_path, bad_inputs):
    manifest, _ = fixture_manifest(tmp_path)
    data = manifest.to_dict()
    data['assets'][0]['construction_inputs'] = bad_inputs
    with pytest.raises(ValueError, match='must be a list'):
        AssetManifest.from_dict(data)
