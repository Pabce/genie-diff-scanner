#!/usr/bin/env python3
"""Build the isolated P33 observer under the shared compute lock."""
import hashlib,json,subprocess
from pathlib import Path
from res_mk_validation_lock import heavy
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/res_p33.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_p33') for s in command]
with heavy('P33 reference build'):subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/res-p33-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/res-p33-build-receipt.json').write_text(json.dumps(dict(command=command,source_sha256=sha(root/'reference/res_p33.cxx'),binary_sha256=sha(root/'out/reference/res_p33')),indent=2)+'\n')
print('P33 reference build complete',flush=True)
