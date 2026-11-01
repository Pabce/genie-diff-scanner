#!/usr/bin/env python3
"""Build the bounded ordinary-factory HEDIS observer; GENIE stays read-only."""
import fcntl,json,subprocess,threading
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/hedis_apfel.cxx').replace('/out/reference/export_genie_runtime','/out/reference/hedis_apfel') for s in command]
prefix=root/'out/reference-deps/apfel-3.1.1'
command += ['-I'+str(prefix/'include'),'-L'+str(prefix/'lib'),'-Wl,-rpath,'+str(prefix/'lib'),'-lAPFEL']
stop=threading.Event()
def pulse():
    while not stop.wait(15):print('HEDIS observer build waiting/running',flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
    with (root/'out/full-port-heavy.lock').open('a+') as lock:
        print('HEDIS observer build waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(command,check=True)
        (root/'out/reference/hedis_apfel-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
finally:stop.set()
