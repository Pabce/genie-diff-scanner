#!/usr/bin/env python3
"""Build the native total-only anomaly-gamma reference adapter."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/anomaly_gamma.cxx')
           .replace('/out/reference/export_genie_runtime','/out/reference/anomaly_gamma') for s in command]
print('Building H3 anomaly-gamma native oracle',flush=True)
subprocess.run(command,check=True)
(root/'out/reference/anomaly_gamma-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
