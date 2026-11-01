#!/usr/bin/env python3
"""Build the isolated native complete-density projection observer."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_smith_moniz_total_refined'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx')
           .replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building native Smith-Moniz full-total diagnostic observer',flush=True);subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',Path(__file__)]
result={'command':command,'binary_sha256':sha(root/f'out/reference/{name}'),'sources':{str(p):sha(p) for p in paths},'scope':'Public native2D XSec with independent unsplit-outer logQ2 Gauss and live inner cuts; literal owning Integral separately diagnostic; no native changes'}
(root/'out/reference/nuclear-smith-moniz-total-refined-build.json').write_text(json.dumps(result,indent=2)+'\n')
