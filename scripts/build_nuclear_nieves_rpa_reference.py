#!/usr/bin/env python3
"""Build the isolated native Nieves RPA dependency observer."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_nieves_rpa'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx')
           .replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building native Nieves RPA dependency observer',flush=True);subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',Path(__file__)]
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),'sources':{str(p):sha(p) for p in paths},'scope':'Linked native relLindhard/deltaLindhard/CNCTCLimUcalc; explicit local nuclear branch; no cross-section or total claim; no native source/layout edits'}
(root/'out/reference/nuclear-nieves-rpa-build.json').write_text(json.dumps(result,indent=2)+'\n')
