#!/usr/bin/env python3
"""Build linked EffectiveSF references without editing GENIE."""
import json,subprocess,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for suffix in ('','_binding'):
 name='nuclear_effective'+suffix
 cmd=json.loads((root/'out/reference/build-command.json').read_text())
 cmd=[x.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for x in cmd]
 subprocess.run(cmd,check=True)
 filename='nuclear-effective'+suffix.replace('_','-')+'-build.json'
 (root/'out/reference'/filename).write_text(json.dumps(dict(command=cmd,source_sha256=sha(root/f'reference/{name}.cxx'),binary_sha256=sha(root/f'out/reference/{name}')),indent=2)+'\n')
