#!/usr/bin/env python3
"""Build the development adapter in out/ using the caller's GENIE environment."""
import json
import os
from pathlib import Path
import shlex
import subprocess

root = Path(__file__).resolve().parents[1]
genie = Path(os.environ['GENIE']).resolve()
out = root / 'out/reference'
out.mkdir(parents=True, exist_ok=True)
def flags(*cmd):
    return shlex.split(subprocess.check_output(cmd, text=True))
command = [os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-I'+str(genie/'src')]
command += flags('root-config', '--cflags')
for tool in ('xml2-config', 'gsl-config', 'log4cpp-config', 'lhapdf-config'):
    command += flags(tool, '--cflags')
command += [str(root/'reference/export_genie_runtime.cxx'), '-o', str(out/'export_genie_runtime')]
command += flags('root-config', '--glibs') + ['-lMinuit', '-lGeom', '-lEG', '-lGenVector', '-lMathMore']
for tool in ('xml2-config', 'gsl-config', 'log4cpp-config', 'lhapdf-config'):
    command += flags(tool, '--libs')
command += flags(str(genie/'bin/genie-config'), '--libs')
for path in (genie/'lib', os.environ.get('PYTHIA6'), subprocess.check_output(['root-config','--libdir'],text=True).strip()):
    if path:
        command += ['-L'+str(path), '-Wl,-rpath,'+str(path)]
print('Building GENIE runtime adapter', flush=True)
subprocess.run(command, check=True)
(out/'build-command.json').write_text(json.dumps(command, indent=2)+'\n')
print(out/'export_genie_runtime')
