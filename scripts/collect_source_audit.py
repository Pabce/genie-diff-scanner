#!/usr/bin/env python3
"""Collect bounded source evidence. This is deliberately not a GENIE resolver.

Only Python's standard library is required. No GENIE code is executed. Output
directories must be fresh so an earlier evidence snapshot is never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone
import xml.etree.ElementTree as ET


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ['git', '-C', str(root), *args], text=True
    ).strip()


def strip_comments(text: str) -> str:
    # Keep string literals and line positions; this is lexical extraction,
    # not a C++ parser, data-flow analysis, or preprocessor.
    pattern = r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/'
    return re.sub(pattern, lambda m: (
        re.sub(r'[^\n]', ' ', m[0]) if m[0].startswith(('//', '/*')) else m[0]
    ), text)


def source_reads(text: str, source: str) -> list[dict]:
    clean = strip_comments(text)
    result = []
    pattern = r'\b(GetParam(?:Def)?|SubAlg)\s*(?:<[^;{}]*?>)?\s*\('
    for m in re.finditer(pattern, clean):
        tail = clean[m.end():]
        key = re.match(r'\s*"([^"\n]+)"', tail)
        result.append({
            'source': source,
            'line': clean.count('\n', 0, m.start()) + 1,
            'call': m[1],
            'literal_key': key[1] if key else None,
            'expression_preview': ' '.join(tail[:200].split())[:180],
            'review_status': 'candidate_not_runtime_verified',
        })
    return result


def xml_entries(path: Path, source: str) -> list[dict]:
    result = []
    for param_set in ET.parse(path).getroot().iter('param_set'):
        for param in param_set.findall('param'):
            result.append({
                'source': source,
                'param_set': param_set.get('name', ''),
                'name': param.get('name', '').strip(),
                'type': param.get('type', ''),
                'value': ' '.join(''.join(param.itertext()).split()),
                'review_status': 'candidate_not_runtime_verified',
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--genie', type=Path, required=True)
    parser.add_argument('--scanner', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scope', type=Path, default=(
        Path(__file__).resolve().parents[1] / 'config/audit-scope.json'))
    args = parser.parse_args()
    scope = json.loads(args.scope.read_text())
    roots = {'genie': args.genie.resolve(), 'scanner': args.scanner.resolve()}
    selected = [(name, rel) for name in roots for rel in scope[name + '_files']]
    missing = [f'{name}:{rel}' for name, rel in selected
               if not (roots[name] / rel).is_file()]
    if missing:
        parser.error('Required source files missing: ' + ', '.join(missing))
    if args.output.exists():
        parser.error('Output already exists; choose a fresh snapshot directory')

    manifest = {
        'schema_version': 1,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': scope['scope'],
        'collector_sha256': digest(Path(__file__)),
        'scope_sha256': digest(args.scope),
        'runtime_verified': False,
        'repositories': {},
        'files': [],
        'assets': [],
    }
    for name, root in roots.items():
        manifest['repositories'][name] = {
            'local_root': str(root), 'commit': git(root, 'rev-parse', 'HEAD'),
            'branch': git(root, 'branch', '--show-current'),
            # Source status only; unrelated output/data directories are excluded.
            'source_status': git(root, 'status', '--porcelain', '--untracked-files=normal',
                                 '--', 'src', 'config', 'README.md', 'PROVENANCE.md', 'docs'),
        }

    entries, reads = [], []
    for index, (name, rel) in enumerate(selected, 1):
        path = roots[name] / rel
        manifest['files'].append({'repository': name, 'path': rel,
                                  'size_bytes': path.stat().st_size,
                                  'sha256': digest(path)})
        if path.suffix == '.xml':
            entries.extend(xml_entries(path, rel))
        elif name == 'genie' and path.suffix in ('.h', '.cxx'):
            reads.extend(source_reads(path.read_text(), rel))
        if index % 25 == 0:
            print(f'Audited {index}/{len(selected)} source/config files', flush=True)

    # Hash only named, relevant assets. Never copy the response tables.
    for asset in scope['assets']:
        path = roots['genie'] / asset['path']
        record = {**asset, 'exists': path.is_file()}
        if path.is_file():
            record.update(size_bytes=path.stat().st_size, sha256=digest(path))
        manifest['assets'].append(record)

    comparisons = []
    for rel in ('ModelConfiguration.xml', 'CommonParam.xml', 'EventGenerator.xml',
                'TuneGeneratorList.xml', 'MECInteractionListGenerator.xml'):
        def values(tune):
            p = roots['genie'] / 'config' / tune / rel
            return {(e['param_set'], e['name']): (e['type'], e['value'])
                    for e in xml_entries(p, str(p))}
        left, right = values('G21_11a'), values('GEM21_11a')
        for key in sorted(left.keys() | right.keys()):
            if left.get(key) != right.get(key):
                comparisons.append({'file': rel, 'param_set': key[0], 'name': key[1],
                                    'G21_11a': left.get(key), 'GEM21_11a': right.get(key)})
    manifest['counts'] = {'source_files': len(selected), 'xml_entries': len(entries),
                          'parameter_read_sites': len(reads),
                          'literal_read_keys': len({r['literal_key'] for r in reads
                                                    if r['literal_key'] is not None}),
                          'dynamic_read_sites': sum(r['literal_key'] is None for r in reads),
                          'assets': len(manifest['assets'])}
    # This bounded collector completes in seconds. Write only after collecting;
    # preserve any incomplete output directory on a write failure for inspection.
    args.output.mkdir(parents=True)
    for name, value in [('manifest.json', manifest), ('parameter-read-sites.json', reads),
                        ('g21-vs-gem21.json', comparisons)]:
        (args.output / name).write_text(json.dumps(value, indent=2) + '\n')
    with (args.output / 'xml-parameter-candidates.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'source', 'param_set', 'name', 'type', 'value', 'review_status'])
        writer.writeheader()
        writer.writerows(entries)
    print(json.dumps(manifest['counts'], indent=2), flush=True)
    print(f'Static evidence saved to {args.output}; runtime verification remains pending.')


if __name__ == '__main__':
    main()
