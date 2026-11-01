#!/usr/bin/env python3
"""Build the separate stationary RPA actual-Pauli-provenance observer."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_nieves_stationary_medium_xml'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx')
           .replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building separate stationary RPA XML observer',flush=True);subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',root/'reference/nuclear_nieves_stationary_native.h',Path(__file__),Path('/Users/pbarham/opt/genie-dev/src/Physics/NuclearState/PauliBlocker.cxx'),Path('/Users/pbarham/opt/genie-dev/src/Physics/NuclearState/PauliBlocker.h')]
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),'sources':{str(p):sha(p) for p in paths},'scope':'Unchanged linked native stationary RPA angular integral; actual global LocalFGM Pauli branch asserted/exported, separate from Nieves IntegralNuclearModel'}
(root/'out/reference/nuclear-nieves-stationary-medium-xml-build.json').write_text(json.dumps(result,indent=2)+'\n')
