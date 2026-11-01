#!/usr/bin/env python3
"""Build independent native radial nodes from the sealed native measure helpers."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_qel_radial_nodes'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[x.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for x in command]
subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),'sources':{p:sha(root/p) for p in (f'reference/{name}.cxx','reference/nuclear_radial.cxx','reference/catalogue_json.h')}}
(root/'out/reference/nuclear-qel-radial-nodes-build.json').write_text(json.dumps(receipt,indent=2)+'\n')
