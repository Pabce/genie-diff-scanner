#!/usr/bin/env python3
"""Build the direct native Patton oracle from the pinned local linker receipt."""
import json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[x.replace('/reference/export_genie_runtime.cxx','/reference/cevns.cxx').replace('/out/reference/export_genie_runtime','/out/reference/cevns') for x in cmd]
print('Building direct Patton CEvNS oracle',flush=True);subprocess.run(cmd,check=True)
(root/'out/reference/cevns-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
