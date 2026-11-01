#!/usr/bin/env python3
"""Build only the separate empirical/SuSAv2 composition observer against unchanged GENIE."""
from pathlib import Path
import json,subprocess
from validate_coherent_ar_dependencies import Slot
ROOT=Path(__file__).resolve().parents[1]
command=json.loads((ROOT/'out/reference/build-command.json').read_text())
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/mec_empirical_tensor_profiled.cxx').replace('/out/reference/export_genie_runtime','/out/reference/mec_empirical_tensor_profiled') for s in command]
with Slot():
    print('Building separate empirical/SuSAv2 native composition observer',flush=True)
    subprocess.run(command,check=True)
    (ROOT/'out/reference/mec-empirical-tensor-profiled-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
