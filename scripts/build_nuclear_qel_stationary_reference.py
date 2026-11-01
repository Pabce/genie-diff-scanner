#!/usr/bin/env python3
"""Build a development-only stationary profile of the linked native oracle."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];name='nuclear_qel_stationary'
command=json.loads((ROOT/'out/reference/build-command.json').read_text())
command=[item.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for item in command]
subprocess.run(command,check=True)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
paths=[ROOT/f'reference/{name}.cxx',ROOT/'reference/nuclear_qel_angular_integral.cxx',
       ROOT/'reference/nuclear_qel_angular_native.h',ROOT/'reference/catalogue_json.h']
result={'command':command,'binary_sha256':sha(ROOT/f'out/reference/{name}'),
        'sources':{str(path.relative_to(ROOT)):sha(path) for path in paths},
        'scope':'Exactly stationary inputs; unchanged native point density and adaptive two-angle oracle'}
out=ROOT/'out/reference/nuclear-qel-stationary-build.json';temporary=out.with_suffix('.tmp')
temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(out)
