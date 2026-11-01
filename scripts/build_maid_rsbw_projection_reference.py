"""Build the isolated named MAID RS BW projection observer under the shared lock."""
import hashlib,json,subprocess
from pathlib import Path
from res_mk_validation_lock import heavy
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/maid_rsbw_projection.cxx').replace('/out/reference/export_genie_runtime','/out/reference/maid_rsbw_projection') for s in command]
with heavy('MAID RS BW projection reference build'):subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/maid-rsbw-projection-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/maid-rsbw-projection-build-receipt.json').write_text(json.dumps(dict(command=command,source_sha256=sha(root/'reference/maid_rsbw_projection.cxx'),binary_sha256=sha(root/'out/reference/maid_rsbw_projection')),indent=2)+'\n')
print('MAID RS BW projection reference build complete',flush=True)
