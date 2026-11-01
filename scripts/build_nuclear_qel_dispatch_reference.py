#!/usr/bin/env python3
"""Build native NewQEL state/dispatch observation without modifying GENIE."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_qel_dispatch'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[f'reference/{name}.cxx','reference/catalogue_json.h','scripts/build_nuclear_qel_dispatch_reference.py']
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),'sources':{p:sha(root/p) for p in paths},'scope':'Native NewQEL cutoff/held-state observation; returned numerical totals unqualified'}
(root/'out/reference/nuclear-qel-dispatch-build.json').write_text(json.dumps(result,indent=2)+'\n')
