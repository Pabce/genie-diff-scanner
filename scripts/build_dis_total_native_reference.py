#!/usr/bin/env python3
"""Build the separate DIS total-contract development oracle under the shared lock."""
import fcntl,json,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/dis_total_native.cxx').replace('/out/reference/export_genie_runtime','/out/reference/dis_total_native') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 print('Native total adapter build waiting for shared lock',flush=True)
 fcntl.flock(lock,fcntl.LOCK_EX)
 print('Building separate DIS/charm adapter',flush=True);subprocess.run(command,check=True)
 (root/'out/reference/dis_total_native-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('DIS/charm adapter ready',flush=True)
