#!/usr/bin/env python3
"""Build the isolated native Nieves provider/table dependency observer."""
import hashlib,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1];genie=Path('/Users/pbarham/opt/genie-dev');name='nuclear_nieves_fermi'
command=json.loads((root/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx',f'/reference/{name}.cxx').replace('/out/reference/export_genie_runtime',f'/out/reference/{name}') for s in command]
print('Building native Nieves provider/table dependency observer',flush=True);subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[root/f'reference/{name}.cxx',root/'reference/catalogue_json.h',Path(__file__)]+[genie/'src'/p for p in ('Physics/QuasiElastic/XSection/NievesQELCCPXSec.h','Physics/QuasiElastic/XSection/NievesQELCCPXSec.cxx','Physics/NuclearState/FermiMomentumTable.h','Physics/NuclearState/FermiMomentumTable.cxx','Physics/NuclearState/FermiMomentumTablePool.cxx','Physics/NuclearState/NuclearUtils.cxx','Physics/NuclearState/LocalFGM.cxx','Physics/NuclearState/FGMBodekRitchie.cxx')]
result=dict(command=command,binary_sha256=sha(root/f'out/reference/{name}'),sources={str(p):sha(p) for p in paths},scope='Linked CNCTCLimUcalc with actual empty-target LocalFGM/FGMBodekRitchie provider selection; explicit native table pointer/readback; no binding/state/xsec/total claim or source/ABI edits')
(root/'out/reference/nuclear-nieves-fermi-build.json').write_text(json.dumps(result,indent=2)+'\n')
