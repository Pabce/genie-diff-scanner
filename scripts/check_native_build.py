#!/usr/bin/env python3
"""Probe native dictionary availability for the pinned inclusive inventory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from genie_diff_scanner.reference.oracle import atomic_json, digest_file

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
genie = Path(os.environ['GENIE']).resolve()
inventory = json.loads((root/'audit/full-port-plan-2026-10-31/inventory.json').read_text())
if subprocess.check_output(['git', '-C', str(genie), 'rev-parse', 'HEAD'], text=True).strip() != inventory['genie_commit']:
    raise ValueError('GENIE identity changed')
classes = {}
for interface, rows in inventory['interface_descendants'].items():
    for row in rows:
        name = 'genie::evtlib::EvtLibPXSec' if row['name'] == 'EvtLibPXSec' else 'genie::'+row['name']
        classes[name] = dict(interface=interface, sources={f: digest_file(genie/f) for f in
                             (row['source'], row['header']) if f})
names = out/'names.txt';names.write_text('\n'.join(sorted(classes))+'\n')
command = json.loads((root/'out/reference/build-command.json').read_text())
command = [x.replace('/reference/export_genie_runtime.cxx', '/reference/native_build_inventory.cxx')
            .replace('/out/reference/export_genie_runtime', '/out/reference/native_build_inventory') for x in command]
print('Building native dictionary inventory adapter', flush=True)
subprocess.run(command, check=True)
atomic_json(out/'build.json', command)
binary = root/'out/reference/native_build_inventory'
identity = dict(genie_commit=inventory['genie_commit'], classes=classes,
                binary_sha256=digest_file(binary), source_sha256=digest_file(root/'reference/native_build_inventory.cxx'),
                libraries={str(p.resolve()): digest_file(p) for p in sorted((genie/'lib').glob('*.dylib'))})
atomic_json(out/'identity.json', identity)
started = time.monotonic()
with (out/'stdout.log').open('w') as log:
    subprocess.run([str(binary), str(names), str(out/'native.json')], check=True,
                    stdout=log, stderr=subprocess.STDOUT, timeout=30)
data = json.loads((out/'native.json').read_text())
loaded = {p:digest_file(p) if Path(p).is_file() else None for p in data['loaded_images']}
atomic_json(out/'loaded-images.json', loaded)
missing = [r['algorithm'] for r in data['classes'] if not r['dictionary_available']]
summary = dict(classes=len(classes), dictionary_present=len(classes)-len(missing),
               missing_reference_dictionary=missing, elapsed_s=time.monotonic()-started,
               qualification='build availability only; no configuration/value promotion',
               hashes={p.name:digest_file(p) for p in out.iterdir() if p.is_file()})
atomic_json(out/'summary.json', summary)
print(json.dumps(summary, indent=2), flush=True)
