#!/usr/bin/env python3
"""Build the isolated Bosted-Christy nuclear-integrals observer under the shared compute lock."""
import hashlib,json,subprocess
from pathlib import Path
from res_mk_validation_lock import heavy
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/bosted_christy_nuclear_integrals.cxx').replace('/out/reference/export_genie_runtime','/out/reference/bosted_christy_nuclear_integrals') for s in command]
with heavy('Bosted-Christy nuclear-integrals reference build'):subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/bosted-christy-nuclear-integrals-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/bosted-christy-nuclear-integrals-build-receipt.json').write_text(json.dumps(dict(command=command,source_sha256=sha(root/'reference/bosted_christy_nuclear_integrals.cxx'),binary_sha256=sha(root/'out/reference/bosted_christy_nuclear_integrals')),indent=2)+'\n')
print('Bosted-Christy nuclear-integrals reference build complete',flush=True)
