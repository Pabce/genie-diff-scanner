#!/usr/bin/env python3
"""Build isolated development-only native free weak reference."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[x.replace('/reference/export_genie_runtime.cxx','/reference/free_weak.cxx').replace('/out/reference/export_genie_runtime','/out/reference/free_weak') for x in command]
print('Building free weak native reference',flush=True)
subprocess.run(command,check=True)
(root/'out/reference/free-weak-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
