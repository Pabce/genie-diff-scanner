#!/usr/bin/env python3
"""Build the isolated native quasielastic form-factor oracle."""
import fcntl,hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/qel_form_factors.cxx').replace('/out/reference/export_genie_runtime','/out/reference/qel_form_factors') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
    print('Provider native build waiting for shared lock',flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX);print('Building provider native adapter',flush=True)
    subprocess.run(command,check=True)
receipt={'source_sha256':hashlib.sha256((root/'reference/qel_form_factors.cxx').read_bytes()).hexdigest(),
         'binary_sha256':hashlib.sha256((root/'out/reference/qel_form_factors').read_bytes()).hexdigest(),'command':command}
(root/'out/reference/qel-form-factors-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/qel-form-factors-build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('Provider build completed; shared lock released',flush=True)
