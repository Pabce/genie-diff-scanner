#!/usr/bin/env python3
"""Build the linked native radial measure oracle, without editing GENIE."""
import json, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[x.replace('/reference/export_genie_runtime.cxx','/reference/nuclear_radial.cxx').replace('/out/reference/export_genie_runtime','/out/reference/nuclear_radial') for x in cmd]
print('Building direct native radial-measure oracle',flush=True)
subprocess.run(cmd,check=True)
(root/'out/reference/nuclear-radial-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
