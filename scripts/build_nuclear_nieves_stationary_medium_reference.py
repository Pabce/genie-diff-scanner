#!/usr/bin/env python3
"""Build the isolated native Nieves stationary angular observer."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_nieves_stationary_medium'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx')
           .replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building native Nieves stationary angular observer',flush=True);subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',root/'reference/nuclear_nieves_stationary_native.h',Path(__file__)]
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),'sources':{str(p):sha(p) for p in paths},'scope':'Linked native Nieves XSec through QELUtils with explicit RPA/Coulomb/provider selectors and QvalueShifter; native public/default-potential bridge and refined linked-integrand projection; actual Lindhard Fermi inputs exported; no native source/ABI edits'}
(root/'out/reference/nuclear-nieves-stationary-medium-build.json').write_text(json.dumps(result,indent=2)+'\n')
