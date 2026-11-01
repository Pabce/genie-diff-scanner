#!/usr/bin/env python3
import json,subprocess,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1];name='nuclear_qel_angular_fixed'
cmd=json.loads((root/'out/reference/build-command.json').read_text());cmd=[x.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for x in cmd]
subprocess.run(cmd,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/nuclear-qel-angular-fixed-build.json').write_text(json.dumps(dict(command=cmd,source_sha256=sha(root/f'reference/{name}.cxx'),binary_sha256=sha(root/f'out/reference/{name}'),header_sha256=sha(root/'reference/nuclear_qel_angular_native.h'),fixed_header_sha256=sha(root/'reference/nuclear_qel_local_fixed_native.h'),adaptive_wrapper_sha256=sha(root/'reference/nuclear_qel_angular_integral.cxx')),indent=2)+'\n')
