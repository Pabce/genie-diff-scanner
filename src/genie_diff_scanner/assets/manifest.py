"""Immutable, portable identities for externally supplied model inputs.

Roots are supplied by the caller; ambient GENIE, ROOT and PDF search paths are
never consulted. A verified snapshot is not a live constructor: changing or
differentiating a construction input requires a fresh, validated builder.
Loader and physics qualification remain separate from byte verification.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Mapping


class AssetConstructionChanged(ValueError):
    """The supplied snapshot cannot represent the requested construction state."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _nonempty(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name} must be a nonempty string')
    return value


@dataclass(frozen=True)
class ConstructionInput:
    """One resolved consumer-qualified input, stored as immutable canonical JSON."""
    consumer: str
    key: str
    value_json: str

    def __post_init__(self):
        _nonempty(self.consumer, 'consumer')
        _nonempty(self.key, 'key')
        if _canonical(json.loads(self.value_json)) != self.value_json:
            raise ValueError('Construction value must be canonical finite JSON')

    @classmethod
    def from_value(cls, consumer, key, value):
        return cls(consumer, key, _canonical(value))

    @property
    def identity(self):
        return self.consumer, self.key


@dataclass(frozen=True)
class AssetRecord:
    id: str
    root: str
    path: str
    sha256: str
    size_bytes: int
    role: str
    loader: str
    policy: str
    source_contract: str
    construction_inputs: tuple[ConstructionInput, ...] = ()

    def __post_init__(self):
        for name in ('id', 'root', 'path', 'loader', 'policy', 'source_contract'):
            _nonempty(getattr(self, name), name)
        path = PurePosixPath(self.path)
        if path.is_absolute() or '..' in path.parts or str(path) != self.path or self.path == '.':
            raise ValueError('Asset paths must be normalized relative POSIX paths')
        if not isinstance(self.sha256, str) or not re.fullmatch('[0-9a-f]{64}', self.sha256):
            raise ValueError('Expected a lowercase SHA-256 digest')
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ValueError('Invalid asset size')
        if self.role not in ('nominal', 'diagnostic'):
            raise ValueError('Asset role must be nominal or diagnostic')
        if not isinstance(self.construction_inputs, tuple) or not all(
                isinstance(x, ConstructionInput) for x in self.construction_inputs):
            raise TypeError('Construction inputs must be an immutable tuple')
        identities = [x.identity for x in self.construction_inputs]
        if len(set(identities)) != len(identities):
            raise ValueError('Duplicate consumer-qualified construction input')


@dataclass(frozen=True)
class VerifiedAsset:
    record: AssetRecord
    payload: bytes


@dataclass(frozen=True)
class AssetManifest:
    records: tuple[AssetRecord, ...]

    def __post_init__(self):
        if not isinstance(self.records, tuple) or not all(isinstance(x, AssetRecord) for x in self.records):
            raise TypeError('Asset records must be an immutable tuple')
        if len({x.id for x in self.records}) != len(self.records):
            raise ValueError('Duplicate asset id')

    @classmethod
    def from_dict(cls, data):
        if set(data) != {'schema_version', 'assets'} or type(data['schema_version']) is not int or data['schema_version'] != 1:
            raise ValueError('Unsupported asset manifest schema')
        if not isinstance(data['assets'], list):
            raise ValueError('Asset list required')
        records = []
        fields = set(AssetRecord.__dataclass_fields__)
        for row in data['assets']:
            if not isinstance(row, dict) or set(row) != fields:
                raise ValueError('Missing or unknown asset manifest fields')
            if not isinstance(row['construction_inputs'], list):
                raise ValueError('Construction inputs must be a list')
            inputs = []
            for item in row['construction_inputs']:
                if not isinstance(item, dict) or set(item) != {'consumer', 'key', 'value'}:
                    raise ValueError('Invalid construction input')
                inputs.append(ConstructionInput.from_value(item['consumer'], item['key'], item['value']))
            records.append(AssetRecord(**{**row, 'construction_inputs': tuple(inputs)}))
        return cls(tuple(records))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self):
        return {'schema_version': 1, 'assets': [dict(
            id=x.id, root=x.root, path=x.path, sha256=x.sha256, size_bytes=x.size_bytes,
            role=x.role, loader=x.loader, policy=x.policy, source_contract=x.source_contract,
            construction_inputs=[{'consumer': p.consumer, 'key': p.key,
                                  'value': json.loads(p.value_json)} for p in x.construction_inputs])
            for x in self.records]}

    @property
    def sha256(self):
        return hashlib.sha256(_canonical(self.to_dict()).encode()).hexdigest()

    def read_verified(self, roots: Mapping[str, Path], *, construction_state=None,
                      varied_parameters=(), allow_diagnostic=False):
        """Read exact bytes after validating every declared constructor input.

        State and variation keys are `(consumer, key)` pairs, never spelling-only
        aliases. Verified bytes are returned so a loader need not reopen a mutable
        path. An empty derivative selection still verifies the entire snapshot.
        """
        state = {} if construction_state is None else construction_state
        varied = set(varied_parameters)
        for identity in (*state, *varied):
            if (not isinstance(identity, tuple) or len(identity) != 2 or
                    not all(isinstance(item, str) and item for item in identity)):
                raise ValueError('Construction state and variations require (consumer, key) identities')
        result = []
        for record in self.records:
            if record.role == 'diagnostic' and not allow_diagnostic:
                raise ValueError(f'Diagnostic asset requires explicit opt-in: {record.id}')
            for parameter in record.construction_inputs:
                identity = parameter.identity
                if identity in varied:
                    raise AssetConstructionChanged(f'Live asset construction required for {identity}')
                if identity not in state or _canonical(state[identity]) != parameter.value_json:
                    raise AssetConstructionChanged(f'Asset construction state changed or missing: {identity}')
            if record.root not in roots:
                raise ValueError(f'Explicit asset root required: {record.root}')
            root = Path(roots[record.root]).resolve(strict=True)
            path = (root/record.path).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f'Asset path escapes supplied root: {record.id}')
            payload = path.read_bytes()
            if len(payload) != record.size_bytes or hashlib.sha256(payload).hexdigest() != record.sha256:
                raise ValueError(f'Asset identity mismatch: {record.id}')
            result.append(VerifiedAsset(record, payload))
        return tuple(result)
