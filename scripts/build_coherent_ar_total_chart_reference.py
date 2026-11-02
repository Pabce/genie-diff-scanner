#!/usr/bin/env python3
"""Bounded read-only native chart-observer build, with shared compute lock."""
import json,subprocess
from pathlib import Path
from validate_coherent_ar_dependencies import Slot
root=Path(__file__).resolve().parents[1]
command=json.loads((root/'out/reference/coherent-ar-projection-build-command.json').read_text())
command=[s.replace('/reference/coherent_ar_projection.cxx','/reference/coherent_ar_total_chart.cxx').replace('/out/reference/coherent_ar_projection','/out/reference/coherent_ar_total_chart') for s in command]
with Slot():
    print('Building independent AR full-support native chart; 90 s cap',flush=True)
    subprocess.run(command,check=True,timeout=90)
    (root/'out/reference/coherent-ar-total-chart-build-command.json').write_text(json.dumps(command,indent=2)+'\n')
print('Independent AR chart observer ready',flush=True)
