#!/usr/bin/env python3
"""Build the direct Nuclear QE suppression oracle from the established native linker receipt."""
import fcntl,json,subprocess,threading
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/nuclear_qel_suppression.cxx').replace('/out/reference/export_genie_runtime','/out/reference/nuclear_qel_suppression') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 stop=threading.Event()
 def progress():
  while not stop.wait(15):print('Nuclear QE suppression build still waiting for shared lock',flush=True)
 print('Nuclear QE suppression build waiting for shared lock',flush=True)
 threading.Thread(target=progress,daemon=True).start()
 fcntl.flock(lock,fcntl.LOCK_EX);stop.set()
 print('Building Nuclear QE suppression native adapter',flush=True);subprocess.run(command,check=True)
 (root/'out/reference/nuclear-qel-suppression-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('Nuclear QE suppression adapter ready',flush=True)
