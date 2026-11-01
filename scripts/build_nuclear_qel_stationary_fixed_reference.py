#!/usr/bin/env python3
"""Build the independent zero-momentum native projection without GENIE edits."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_qel_stationary_fixed'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx')
           .replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[f'reference/{name}.cxx','reference/nuclear_qel_stationary_fixed_native.h',
       'reference/nuclear_qel_angular_native.h','reference/catalogue_json.h',
       'scripts/build_nuclear_qel_stationary_fixed_reference.py']
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),
        'sources':{p:sha(root/p) for p in paths},'scope':'Exactly zero spatial momentum; unsquared native affine cuts'}
(root/'out/reference/nuclear-qel-stationary-fixed-build.json').write_text(json.dumps(result,indent=2)+'\n')
