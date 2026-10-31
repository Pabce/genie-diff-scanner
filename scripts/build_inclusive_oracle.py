#!/usr/bin/env python3
"""Build the development oracle from the existing pinned native flags."""
import hashlib
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
command = json.loads((root / 'out/reference/build-command.json').read_text())
command = [x.replace('/reference/export_genie_runtime.cxx', '/reference/inclusive_oracle.cxx')
            .replace('/out/reference/export_genie_runtime', '/out/reference/inclusive_oracle')
           for x in command]
print('Building generic inclusive oracle', flush=True)
subprocess.run(command, check=True)
out = root / 'out/reference/inclusive_oracle'
(out.parent / 'inclusive-oracle-build.json').write_text(json.dumps({
    'command': command, 'binary_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
    'source_sha256': hashlib.sha256((root/'reference/inclusive_oracle.cxx').read_bytes()).hexdigest(),
}, indent=2) + '\n')
print(out, flush=True)
