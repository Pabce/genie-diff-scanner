#!/usr/bin/env python3
"""Build the direct compact DIS density oracle from the established native linker receipt."""
import fcntl,json,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/dis_density_batch.cxx').replace('/out/reference/export_genie_runtime','/out/reference/dis_density_batch') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 while True:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:print('compact DIS density build waiting for shared lock',flush=True);time.sleep(10)
 print('Building compact DIS density native adapter',flush=True);subprocess.run(command,check=True)
 (root/'out/reference/dis_density_batch-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('compact DIS density adapter ready',flush=True)
