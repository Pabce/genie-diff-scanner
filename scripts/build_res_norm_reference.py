#!/usr/bin/env python3
import json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[x.replace('/reference/export_genie_runtime.cxx','/reference/res_norm.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_norm') for x in cmd]
subprocess.run(cmd,check=True)
(root/'out/reference/res-norm-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
