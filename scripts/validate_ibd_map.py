#!/usr/bin/env python3
"""Check native IBD map selectors without repairing the upstream PDG/Z mismatch."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models.ibd import select_native_ibd_model

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    prior=json.loads((ROOT/'audit/full-port-execution-2026-10-31/ibd/qualification-v2/identity.json').read_text())
    sources=list(prior['files'])+[ROOT/'reference/ibd_map.cxx',ROOT/'out/reference/ibd_map-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/ibd_map',sources,genie=GENIE)
    rows=[[target,hit,probe,.02] for target in (1000010010,1000000010,1000060120,1000080160,1000080170)
          for probe,hit in ((12,2112),(-12,2212))]
    checks=[]
    for mode in ('default','pdg','isotope'):
        raw=native(mode,rows)
        refinements={} if mode=='default' else {1000080160:'genie::KLVOxygenIBDPXSec/Default'}
        for r,v in zip(rows,raw[1:]):
            selected=select_native_ibd_model(r[0],refinements=refinements,isotopes_use_same_model=mode!='pdg')
            assert selected.model==v['selected']+'/'+v['config']
        oxygen=[v for v in raw[1:] if v['target']==1000080160]
        if mode=='pdg':assert all(v['valid_process'] and v['total']>0 for v in oxygen)
        else:assert all(not v['valid_process'] and v['total']==0 for v in oxygen)
        checks.append(dict(mode=mode,rows=len(rows),state='native_selector_match',
            isotope_refinement_inactive=mode=='isotope',oxygen_native_results=oxygen))
    summary=dict(state='passed',algorithm='genie::IBDXSecMap/Default',checks=checks,
        active_continuous_XML_parameters=[],discrete_dependencies=['IBDNucXSecModel','IBDNucXSecModel@Pdg=','IsotopesUseSameModel'],
        native_compatibility='LoadConfig stores Z keys for isotope mode, but SelectModel always looks up full PDG; overrides then inactive.',
        identity_hash=native.identity_hash,full_tune_complete=False,
        unsupported_selected_physics='An invalid selected model/target remains unsupported, not an accepted physical zero.')
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'processing-identity.json',{str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),ROOT/'src/genie_diff_scanner/models/ibd.py']})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    print('Waiting for shared compute lock: IBD map',flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
