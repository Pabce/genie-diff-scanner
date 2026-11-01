#!/usr/bin/env python3
"""Build the linked native radial contract exporter without native mutations."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_qel_radial'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[x.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for x in command]
subprocess.run(command,check=True)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
receipt={'command':command,'source_sha256':sha(root/f'reference/{name}.cxx'),'binary_sha256':sha(root/f'out/reference/{name}'),'catalogue_header_sha256':sha(root/'reference/catalogue_json.h')}
(root/'out/reference/nuclear-qel-radial-build.json').write_text(json.dumps(receipt,indent=2)+'\n')
