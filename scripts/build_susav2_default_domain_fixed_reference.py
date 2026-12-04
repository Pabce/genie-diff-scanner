#!/usr/bin/env python3
"""Build the separately reviewed native observed-node full-domain observer."""
import argparse,json,subprocess
from pathlib import Path
from susav2_default_domain_common import ROOT,BASE,slot,sha,read
from genie_diff_scanner.inventory.native import atomic_json

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--review',type=Path,required=True);args=ap.parse_args()
review=read(args.review)
assert review['passed_source_review']
out=BASE/'fixed-observer-v1';out.mkdir(parents=True,exist_ok=True)
source=ROOT/'reference/susav2_default_domain_fixed.cxx';binary=ROOT/'out/reference/susav2_default_domain_fixed'
assert review['sha256']==sha(source)
command=read(ROOT/'out/reference/qel-susav2-total-domain-checked-build-command.json')
command=[s.replace('/reference/qel_susav2_total_domain_checked.cxx','/reference/susav2_default_domain_fixed.cxx').replace('/out/reference/qel_susav2_total_domain_checked','/out/reference/susav2_default_domain_fixed') for s in command]
assert str(source) in command
with slot('build independent fixed native observer'):
    subprocess.run(command,check=True)
    atomic_json(out/'build.json',dict(command=command,source={str(source):sha(source)},review={str(args.review.resolve()):sha(args.review)},binary={str(binary):sha(binary)}))
