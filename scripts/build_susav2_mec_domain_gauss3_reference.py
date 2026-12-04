#!/usr/bin/env python3
"""Build dedicated unchanged-native-density MEC domain observer."""
import subprocess
from susav2_mec_domain_common import ROOT,BASE,read,sha,slot
from genie_diff_scanner.inventory.native import atomic_json
source=ROOT/'reference/susav2_mec_default_domain_gauss3.cxx';binary=ROOT/'out/reference/susav2_mec_default_domain_gauss3'
command=read(ROOT/'out/reference/build-command.json')
command=[s.replace('/reference/export_genie_runtime.cxx','/reference/susav2_mec_default_domain_gauss3.cxx').replace('/out/reference/export_genie_runtime','/out/reference/susav2_mec_default_domain_gauss3') for s in command]
assert str(source) in command
out=BASE/'observer-gauss3-v1';out.mkdir(parents=True,exist_ok=True)
with slot('build Gauss3 MEC observed-node observer'):
    subprocess.run(command,check=True)
    atomic_json(out/'build.json',dict(command=command,sources={str(source):sha(source),str(ROOT/'reference/catalogue_json.h'):sha(ROOT/'reference/catalogue_json.h')},binary={str(binary):sha(binary)}))
