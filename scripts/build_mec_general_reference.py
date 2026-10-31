#!/usr/bin/env python3
"""Build the direct MEC reference using existing linker receipt, under one lock."""
import fcntl
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
command = json.loads((root/'out/reference/build-command.json').read_text())
command = [s.replace('/reference/export_genie_runtime.cxx', '/reference/mec_general.cxx')
            .replace('/out/reference/export_genie_runtime', '/out/reference/mec_general') for s in command]
with (root/'out/full-port-heavy.lock').open('a+') as lock:
    print('Waiting for shared compute lock for MEC adapter build', flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    print('Building direct MEC reference', flush=True)
    subprocess.run(command, check=True)
    (root/'out/reference/mec-general-build-command.json').write_text(json.dumps(command, indent=2)+'\n')
print('MEC adapter build complete', flush=True)
