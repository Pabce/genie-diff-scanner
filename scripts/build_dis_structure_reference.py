#!/usr/bin/env python3
"""Build the isolated development-only DIS structure-function oracle."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/dis_structure.cxx').replace('/out/reference/export_genie_runtime','/out/reference/dis_structure') for s in command]
print('Building native DIS structure adapter',flush=True)
subprocess.run(command,check=True)
(root/'out/reference/dis_structure-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
