#!/usr/bin/env python3
"""Build output-only bridge of the accepted independent native observer."""
import json,subprocess
from pathlib import Path
from susav2_default_domain_common import ROOT,BASE,slot,sha
from genie_diff_scanner.inventory.native import atomic_json

out=BASE/'observer-v1';out.mkdir(parents=True,exist_ok=True)
original=ROOT/'reference/qel_susav2_total_domain_checked.cxx'
bridge=ROOT/'reference/susav2_default_domain.cxx'
command=json.loads((ROOT/'out/reference/qel-susav2-total-domain-checked-build-command.json').read_text())
command=[s.replace(str(original),str(bridge)).replace('/out/reference/qel_susav2_total_domain_checked','/out/reference/susav2_default_domain') for s in command]
assert str(bridge) in command
with slot('build output-only native observer'):
    subprocess.run(command,check=True)
    atomic_json(out/'build.json',dict(command=command,original_source={str(original):sha(original)},bridge_source={str(bridge):sha(bridge)},binary={str(ROOT/'out/reference/susav2_default_domain'):sha(ROOT/'out/reference/susav2_default_domain')}))
