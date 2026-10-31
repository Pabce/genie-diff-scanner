#!/usr/bin/env python3
"""Build only the development elastic oracle using recorded native flags."""
import json
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[x.replace('/reference/export_genie_runtime.cxx','/reference/elastic_form_factors.cxx').replace('/out/reference/export_genie_runtime','/out/reference/elastic_form_factors') for x in command]
print('Building development-only elastic oracle',flush=True)
subprocess.run(command,check=True)
(root/'out/reference/elastic-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
