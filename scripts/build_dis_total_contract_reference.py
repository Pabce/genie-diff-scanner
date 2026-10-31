#!/usr/bin/env python3
"""Build the separate DIS total-contract development oracle under the shared lock."""
import fcntl,json,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/dis_total_contract.cxx').replace('/out/reference/export_genie_runtime','/out/reference/dis_total_contract') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
 while True:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:print('DIS/charm build waiting for shared lock',flush=True);time.sleep(15)
 print('Building separate DIS/charm adapter',flush=True);subprocess.run(command,check=True)
 (root/'out/reference/dis_total_contract-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('DIS/charm adapter ready',flush=True)
