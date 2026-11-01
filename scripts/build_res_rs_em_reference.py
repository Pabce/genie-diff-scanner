"""Build the isolated named MAID RS line shape observer under the shared lock."""
import hashlib,json,subprocess
from pathlib import Path
from res_mk_validation_lock import heavy
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/res_rs_em.cxx').replace('/out/reference/export_genie_runtime','/out/reference/res_rs_em') for s in command]
with heavy('MAID RS line shape reference build'):subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'out/reference/res-rs-em-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
(root/'out/reference/res-rs-em-build-receipt.json').write_text(json.dumps(dict(command=command,source_sha256=sha(root/'reference/res_rs_em.cxx'),binary_sha256=sha(root/'out/reference/res_rs_em')),indent=2)+'\n')
print('MAID RS line shape reference build complete',flush=True)
