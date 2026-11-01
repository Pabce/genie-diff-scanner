#!/usr/bin/env python3
"""Build the independent compact Bardin IMD density oracle without changing GENIE."""
import fcntl,json,subprocess,threading
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/bardin.cxx').replace('/out/reference/export_genie_runtime','/out/reference/bardin') for s in command]
stop=threading.Event()
def pulse():
    while not stop.wait(15):print('Bardin IMD oracle build waiting/running',flush=True)
threading.Thread(target=pulse,daemon=True).start()
try:
    with (root/'out/full-port-heavy.lock').open('a+') as lock:
        print('Bardin IMD oracle build waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(command,check=True)
        (root/'out/reference/bardin-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
finally:stop.set()
