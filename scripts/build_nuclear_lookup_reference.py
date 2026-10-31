#!/usr/bin/env python3
"""Build the independent ROOT-axis oracle without unrelated GENIE libraries."""
import hashlib,json,shlex,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];config=shutil.which('root-config')
if config is None:raise RuntimeError('ROOT root-config is required for the development oracle')
flags=shlex.split(subprocess.check_output([config,'--cflags','--libs'],text=True))
cmd=['c++','-std=c++17','-O2',*flags,str(root/'reference/nuclear_lookup.cxx'),'-o',str(root/'out/reference/nuclear_lookup')]
subprocess.run(cmd,check=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/nuclear-lookup-build.json').write_text(json.dumps(dict(command=cmd,source_sha256=sha(root/'reference/nuclear_lookup.cxx'),binary_sha256=sha(root/'out/reference/nuclear_lookup')),indent=2)+'\n')
