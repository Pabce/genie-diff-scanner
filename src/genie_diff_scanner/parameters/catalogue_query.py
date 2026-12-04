"""Read a sealed source catalogue without importing any physics runtime.

This is a metadata API. A catalogued coordinate is not necessarily an active,
implemented, numerically validated or differentiable fit parameter.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .source_contracts import sha256


def _checked(root, reference):
    path = (root / reference['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Catalogue reference escapes the repository')
    if sha256(path) != reference['sha256']:
        raise ValueError('Catalogue identity changed: ' + str(path))
    return path


class SourceCatalogue:
    """Keep tune, consumer, key and source read identities separate."""

    def __init__(self, index, *, root):
        self.root = Path(root).resolve()
        index = Path(index).resolve()
        seal = json.loads(index.with_name('receipt.json').read_text())
        relative = str(index.relative_to(self.root))
        if seal['outputs'].get(relative) != sha256(index):
            raise ValueError('Unsealed catalogue index')
        self.index = json.loads(index.read_text())
        source = _checked(self.root, self.index['source_review'])
        self.review = json.loads(source.read_text())
        self._tunes = {row['tune']: row for row in self.index['tunes']}
        if len(self._tunes) != len(self.index['tunes']):
            raise ValueError('Ambiguous duplicate tune identity')
        self._loaded = {}

    @property
    def tunes(self):
        return tuple(sorted(self._tunes))

    def tune(self, name):
        if name not in self._tunes:
            raise KeyError('Tune is not in this sealed catalogue: ' + name)
        if name not in self._loaded:
            ref = self._tunes[name]
            path = _checked(self.root, ref)
            receipt = _checked(self.root, {'path': ref['receipt'],
                                          'sha256': ref['receipt_sha256']})
            if json.loads(receipt.read_text())['sha256'] != ref['sha256']:
                raise ValueError('Binding receipt disagrees with the index')
            with gzip.open(path, 'rt') as stream:
                self._loaded[name] = json.load(stream)
        return self._loaded[name]

    def parameters(self, tune, *, consumer=None, key=None, category=None):
        """Return every matching read, including defaults and failure records.

        Filtering uses exact identities; matching key spellings are never
        merged. Read-specific activity/domain/cache rules accompany each row.
        """
        for row in self.tune(tune)['parameters']:
            if consumer is not None and row['consumer'] != consumer:
                continue
            if key is not None and row.get('key') != key:
                continue
            if category is not None and row['category'] != category:
                continue
            yield dict(row, source_contract=self.review['reads'][row['read']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--tune')
    parser.add_argument('--consumer')
    parser.add_argument('--key')
    parser.add_argument('--category')
    args = parser.parse_args()
    catalogue = SourceCatalogue(args.index, root=args.root)
    result = (list(catalogue.parameters(args.tune, consumer=args.consumer,
                                       key=args.key, category=args.category))
              if args.tune else {'tunes': catalogue.tunes,
                                'summary': catalogue.index['summary']})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
