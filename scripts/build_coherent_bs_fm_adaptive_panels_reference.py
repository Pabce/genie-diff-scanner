#!/usr/bin/env python3
"""Build the direct BS FM coherent oracle from the established native linker receipt."""
import fcntl,json,subprocess,threading
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/coherent_bs_fm_adaptive_panels.cxx').replace('/out/reference/export_genie_runtime','/out/reference/coherent_bs_fm_adaptive_panels') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 stop=threading.Event()
 def progress():
  while not stop.wait(15):print('BS FM coherent build still waiting for shared lock',flush=True)
 print('BS FM coherent build waiting for shared lock',flush=True)
 threading.Thread(target=progress,daemon=True).start()
 fcntl.flock(lock,fcntl.LOCK_EX);stop.set()
 print('Building BS FM coherent native adapter',flush=True);subprocess.run(command,check=True)
 (root/'out/reference/coherent-bs-fm-adaptive-panels-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('BS FM coherent adapter ready',flush=True)
