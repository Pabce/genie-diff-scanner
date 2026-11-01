#!/usr/bin/env python3
"""Build the isolated native Nieves bound-nucleus averaged tensor dependency observer."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];genie=Path('/Users/pbarham/opt/genie-dev');name='nuclear_nieves_averaged'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building native Nieves bound-nucleus averaged tensor dependency observer',flush=True);subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',Path(__file__)]+[genie/'src'/p for p in ('Physics/QuasiElastic/XSection/NievesQELCCPXSec.h','Physics/QuasiElastic/XSection/NievesQELCCPXSec.cxx','Physics/NuclearState/FermiMomentumTable.h','Physics/NuclearState/FermiMomentumTable.cxx','Physics/NuclearState/FermiMomentumTablePool.cxx','Physics/NuclearState/NuclearUtils.cxx','Physics/NuclearState/LocalFGM.cxx','Physics/NuclearState/FGMBodekRitchie.cxx')]
result=dict(command=command,binary_sha256=sha(root/f'out/reference/{name}'),sources={str(p):sha(p) for p in paths},scope='Linked LmunuAnumu PrintDebugData=true bound-nucleus only; actual provider/table and RPA readbacks, no free/OnShell/state/xsec/total claim or source/ABI edits')
(root/'out/reference/nuclear-nieves-averaged-build.json').write_text(json.dumps(result,indent=2)+'\n')
