#!/usr/bin/env python3
"""Build the isolated native free COM-total reference, keeping GENIE read-only."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[x.replace('/reference/export_genie_runtime.cxx','/reference/free_weak_com.cxx').replace('/out/reference/export_genie_runtime','/out/reference/free_weak_com') for x in command]
print('Building free weak COM native reference',flush=True)
subprocess.run(command,check=True)
(root/'out/reference/free-weak-com-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/free-weak-com-build-receipt.json').write_text(json.dumps({
    'source_sha256':hashlib.sha256((root/'reference/free_weak_com.cxx').read_bytes()).hexdigest(),
    'binary_sha256':hashlib.sha256((root/'out/reference/free_weak_com').read_bytes()).hexdigest(),
    'command':command},indent=2)+'\n')
