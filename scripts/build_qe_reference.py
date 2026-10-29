#!/usr/bin/env python3
"""Build separate QE reference using the recorded local runtime-adapter flags."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[x.replace('/reference/export_genie_runtime.cxx','/reference/qe_c12.cxx').replace('/out/reference/export_genie_runtime','/out/reference/qe_c12') for x in command]
subprocess.run(command,check=True)
(root/'out/reference/qe-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
