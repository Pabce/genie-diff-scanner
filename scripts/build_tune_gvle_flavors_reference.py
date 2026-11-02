#!/usr/bin/env python3
"""Build only the development GVLE Default free-H driver oracle."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/tune_gvle_flavors.cxx').replace('/out/reference/export_genie_runtime','/out/reference/tune_gvle_flavors') for s in command]
print('Building bounded GVLE oracle',flush=True)
subprocess.run(command,check=True)
(root/'out/reference/tune_gvle_flavors-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
