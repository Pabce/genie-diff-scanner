"""Build the isolated named MAID fallback composition observer under the shared lock."""
import hashlib,json,subprocess
from pathlib import Path
from res_mk_validation_lock import heavy
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/maid_fallback.cxx').replace('/out/reference/export_genie_runtime','/out/reference/maid_fallback') for s in command]
with heavy('MAID fallback composition reference build'):subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/maid-fallback-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/maid-fallback-build-receipt.json').write_text(json.dumps(dict(command=command,source_sha256=sha(root/'reference/maid_fallback.cxx'),binary_sha256=sha(root/'out/reference/maid_fallback')),indent=2)+'\n')
print('MAID fallback composition reference build complete',flush=True)
