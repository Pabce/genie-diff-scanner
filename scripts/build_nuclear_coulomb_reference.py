#!/usr/bin/env python3
"""Build a header-access observer of the linked native Nieves potential."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_coulomb'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx')
           .replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building linked native Nieves Coulomb observer',flush=True)
subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',Path(__file__),
 Path('/Users/pbarham/opt/genie-dev/src/Physics/QuasiElastic/XSection/NievesQELCCPXSec.h')]
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),
 'sources':{str(p):sha(p) for p in paths},'scope':'Header-only access to unchanged linked vcr; independent split projection of public native integrand'}
(root/'out/reference/nuclear-coulomb-build.json').write_text(json.dumps(result,indent=2)+'\n')
