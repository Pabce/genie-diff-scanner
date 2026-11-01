"""Build the isolated named MAID stationary nuclear observer under the shared lock."""
import hashlib,json,subprocess
from pathlib import Path
from res_mk_validation_lock import heavy
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/maid_nuclear.cxx').replace('/out/reference/export_genie_runtime','/out/reference/maid_nuclear') for s in command]
with heavy('MAID stationary nuclear reference build'):subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/maid-nuclear-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/maid-nuclear-build-receipt.json').write_text(json.dumps(dict(command=command,source_sha256=sha(root/'reference/maid_nuclear.cxx'),binary_sha256=sha(root/'out/reference/maid_nuclear')),indent=2)+'\n')
print('MAID stationary nuclear reference build complete',flush=True)
