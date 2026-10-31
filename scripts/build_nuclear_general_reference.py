#!/usr/bin/env python3
"""Build the direct native nuclear oracle using recorded local linker flags."""
import json, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[x.replace('/reference/export_genie_runtime.cxx','/reference/nuclear_general.cxx').replace('/out/reference/export_genie_runtime','/out/reference/nuclear_general') for x in cmd]
print('Building direct native nuclear-measure oracle',flush=True)
subprocess.run(cmd,check=True)
(root/'out/reference/nuclear-general-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
