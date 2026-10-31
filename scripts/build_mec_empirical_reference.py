#!/usr/bin/env python3
"""Build the direct Empirical MEC oracle from the established native linker receipt."""
import fcntl,json,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/mec_empirical.cxx').replace('/out/reference/export_genie_runtime','/out/reference/mec_empirical') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 while True:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:print('Empirical MEC build waiting for shared lock',flush=True);time.sleep(10)
 print('Building Empirical MEC native adapter',flush=True);subprocess.run(command,check=True)
 (root/'out/reference/mec-empirical-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('Empirical MEC adapter ready',flush=True)
