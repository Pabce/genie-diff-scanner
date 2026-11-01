#!/usr/bin/env python3
"""Build the direct Rein DFR history oracle from the established native linker receipt."""
import fcntl,json,subprocess,threading
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/diffractive_history.cxx').replace('/out/reference/export_genie_runtime','/out/reference/diffractive_history') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 stop=threading.Event()
 def progress():
  while not stop.wait(15):print('Rein DFR history build still waiting for shared lock',flush=True)
 print('Rein DFR history build waiting for shared lock',flush=True)
 threading.Thread(target=progress,daemon=True).start()
 fcntl.flock(lock,fcntl.LOCK_EX);stop.set()
 print('Building Rein DFR history native adapter',flush=True);subprocess.run(command,check=True)
 (root/'out/reference/diffractive-history-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('Rein DFR history adapter ready',flush=True)
