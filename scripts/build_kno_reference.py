"""Build the read-only KNO oracle with the established native runtime flags."""
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[1]
cmd=json.loads((root/'out/reference/build-command.json').read_text())
cmd=[x.replace('/reference/export_genie_runtime.cxx','/reference/kno_domain.cxx')
       .replace('/out/reference/export_genie_runtime','/out/reference/kno_domain') for x in cmd]
subprocess.run(cmd,check=True)
(root/'out/reference/kno-build-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
