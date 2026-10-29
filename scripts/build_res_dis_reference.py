#!/usr/bin/env python3
"""Build elementary RES/DIS oracle using the recorded GENIE compiler flags."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[x.replace('/reference/export_genie_runtime.cxx','/reference/res_dis.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_dis') for x in command]
subprocess.run(command,check=True)
(root/'out/reference/res-dis-build-command.json').write_text(json.dumps(command,indent=2)+'\n')

command=[x.replace('/reference/res_dis.cxx','/reference/grv_topology.cxx').replace('/out/reference/res_dis','/out/reference/grv_topology') for x in command]
subprocess.run(command,check=True)
(root/'out/reference/grv-topology-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
