#!/usr/bin/env python3
"""Build the separate weak MK2020 native deterministic quadrature density/total oracle, preserving sealed RS identity."""
import fcntl,hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[s.replace('/reference/export_genie_runtime.cxx','/reference/res_mk_quadrature.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_mk_quadrature') for s in cmd]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
    print('Weak MK2020 native deterministic quadrature build waiting for shared lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);subprocess.run(cmd,check=True)
receipt={'command':cmd,'source_sha256':hashlib.sha256((root/'reference/res_mk_quadrature.cxx').read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256((root/'out/reference/res_mk_quadrature').read_bytes()).hexdigest()}
(root/'out/reference/res-mk-quadrature-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
(root/'out/reference/res-mk-quadrature-build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('Weak MK2020 native deterministic quadrature build completed',flush=True)
