#!/usr/bin/env python3
"""Build the scanner-backed nuclear oracle without editing either reference repo."""
import json, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[x.replace('/reference/export_genie_runtime.cxx','/reference/nuclear_inelastic.cxx').replace('/out/reference/export_genie_runtime','/out/reference/nuclear_inelastic') for x in cmd]
cmd.insert(1,'-I/Users/pbarham/opt/genie-xsec-scan/src')
subprocess.run(cmd,check=True)
(root/'out/reference/nuclear-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
