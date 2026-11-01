#!/usr/bin/env python3
"""Build the isolated direct nuclear RES oracle under the shared heavy lock."""
import hashlib,json,subprocess
from pathlib import Path
from res_mk_validation_lock import heavy
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/res_nuclear_mk_integrals.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_nuclear_mk_integrals') for s in command]
with heavy('nuclear MK integral reference build'):
    subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt={'command':command,'source_sha256':sha(root/'reference/res_nuclear_mk_integrals.cxx'),'binary_sha256':sha(root/'out/reference/res_nuclear_mk_integrals')}
(root/'out/reference/res-nuclear-mk-integrals-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/res-nuclear-mk-integrals-build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('Nuclear RES reference build completed',flush=True)
