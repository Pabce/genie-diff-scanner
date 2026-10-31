#!/usr/bin/env python3
"""Build the separate weak RS density/total oracle, preserving helicity identity."""
import fcntl,hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[s.replace('/reference/export_genie_runtime.cxx','/reference/res_weak_xsec.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_weak_xsec') for s in cmd]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
    print('Weak RS xsec build waiting for shared lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);subprocess.run(cmd,check=True)
receipt={'command':cmd,'source_sha256':hashlib.sha256((root/'reference/res_weak_xsec.cxx').read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256((root/'out/reference/res_weak_xsec').read_bytes()).hexdigest()}
(root/'out/reference/res-weak-xsec-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
(root/'out/reference/res-weak-xsec-build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('Weak RS xsec build completed',flush=True)
