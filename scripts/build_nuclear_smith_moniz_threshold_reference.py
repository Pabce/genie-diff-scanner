#!/usr/bin/env python3
"""Build the isolated native Smith-Moniz table/utility observer."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_smith_moniz_threshold'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx')
           .replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building native Smith-Moniz density/utility observer',flush=True);subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',Path(__file__)]
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),'sources':{str(p):sha(p) for p in paths},'scope':'Public E_nu_thr_SM plus independent 80/120-step derivative-free minimization and root using linked native Q2lim1_SM; diagnostic cached-scalar and table hooks; no native source/ABI or PDG mutation'}
(root/'out/reference/nuclear-smith-moniz-threshold-build.json').write_text(json.dumps(result,indent=2)+'\n')
