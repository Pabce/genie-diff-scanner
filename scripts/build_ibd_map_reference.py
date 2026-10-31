#!/usr/bin/env python3
"""Build a narrow native IBD mapping inspector."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/ibd_map.cxx')
           .replace('/out/reference/export_genie_runtime','/out/reference/ibd_map') for s in command]
print('Building native IBD mapping inspector',flush=True)
subprocess.run(command,check=True)
(root/'out/reference/ibd_map-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
