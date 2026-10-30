#!/usr/bin/env python3
"""Build the scanner-backed nuclear oracle without editing either reference repo."""
import argparse, json, subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--output-name',default='nuclear_inelastic');a=ap.parse_args()
if Path(a.output_name).name!=a.output_name:raise ValueError('Expected a basename')
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[x.replace('/reference/export_genie_runtime.cxx','/reference/nuclear_inelastic.cxx').replace('/out/reference/export_genie_runtime','/out/reference/nuclear_inelastic') for x in cmd]
cmd.insert(1,'-I/Users/pbarham/opt/genie-xsec-scan/src')
cmd=[x.replace('/out/reference/nuclear_inelastic','/out/reference/'+a.output_name) for x in cmd]
subprocess.run(cmd,check=True)
receipt='nuclear-build-command.json' if a.output_name=='nuclear_inelastic' else a.output_name+'-build-command.json'
(root/'out/reference'/receipt).write_text(json.dumps(cmd,indent=2)+'\n')
