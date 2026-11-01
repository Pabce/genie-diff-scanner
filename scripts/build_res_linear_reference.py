#!/usr/bin/env python3
"""Build isolated public-method RES composition observer; GENIE remains read-only."""
import fcntl,json,subprocess,threading
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/res_linear.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_linear') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 stop=threading.Event()
 def pulse():
  while not stop.wait(15):print('RES composition observer build waiting for shared lock',flush=True)
 threading.Thread(target=pulse,daemon=True).start();print('RES composition observer build queued',flush=True)
 fcntl.flock(lock,fcntl.LOCK_EX);stop.set();print('Building RES composition observer',flush=True)
 subprocess.run(command,check=True)
 (root/'out/reference/res-linear-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('RES composition observer ready',flush=True)
