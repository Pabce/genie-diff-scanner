#!/usr/bin/env python3
"""Compare a full-panel native adaptive observer to stored pure FM rules."""
from pathlib import Path
import argparse, json, time
from direct_native_campaign import DirectCampaign, sha
from validate_coherent_bs_fm import NATIVE_SOURCES
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')

def campaign(out):
    native_sources = [ROOT/'reference/coherent_bs_fm_adaptive_panels.cxx',ROOT/'reference/catalogue_json.h',
        ROOT/'out/reference/coherent-bs-fm-adaptive-panels-build-command.json']+[GENIE/'src'/p for p in NATIVE_SOURCES]
    return DirectCampaign(out,ROOT/'out/reference/coherent_bs_fm_adaptive_panels',native_sources,genie=GENIE,
        timeout=180,native_profile='FM_Q2_y_t_native_adaptive_full_live_panels;explicit_signed_values;NEval_and_caps;not_default_Integral')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--pure-dir',required=True,type=Path,nargs='+')
    parser.add_argument('--order',type=int,default=16)
    parser.add_argument('--tolerance',type=float,default=2e-6)
    parser.add_argument('--cap',type=int,default=3200000)
    args = parser.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    paths=[Path(__file__),ROOT/'reference/coherent_bs_fm_adaptive_panels.cxx',ROOT/'scripts/validate_coherent_bs_fm.py']
    paths += [ROOT/'src/genie_diff_scanner/models'/p for p in ('coherent_bs_fm.py','coherent_bs_fm_integrals.py','coherent_bs.py','coherent_bs_integrals.py','coherent_rs.py','mec_map_roots.py')]
    sources={str(p):sha(p) for p in paths}
    identity=dict(sources=sources,pure_directories=[str(p.resolve()) for p in args.pure_dir],order=args.order,tolerance=args.tolerance,cap=args.cap,gate=2e-6)
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    atomic_json(ip,identity)
    with Slot():native=campaign(out)
    reports=[]
    for index,directory in enumerate(args.pure_dir):
        directory=directory.resolve(); pidentity=json.loads((directory/'processing-identity.json').read_text())
        pure_path=directory/f'rule-{args.order}.json';pure=json.loads(pure_path.read_text())
        for path,digest in pidentity['sources'].items():
            if '/src/genie_diff_scanner/models/' in path:assert sha(path)==digest
        output=out/f'case-{index}.json'
        if output.exists():
            report=json.loads(output.read_text());assert report['pure_sha256']==sha(pure_path)
        else:
            with Slot():
                assert sources=={str(p):sha(p) for p in paths}
                rows=[[1000060120,14,int(pidentity['current']=='CC'),3.,args.tolerance,args.cap,3]]
                overrides={'model::COH-UseRSPionXSec':pidentity['response']}
                print('FM native full-panel adaptive',pidentity['current'],pidentity['response'],args.order,flush=True)
                raw=native('BergerSehgalFM',rows,overrides)
                for key,value in pure['parameters'].items():
                    consumer,name=('integrator_registry',key.split('::')[1]) if '::' in key else ('registry',key)
                    assert raw[0][consumer][name]['value']==value
                relative=abs(raw[1]['value']-pure['value'])/abs(pure['value'])
                assessed=raw[1]['status']==0 and all(pan['status']==0 and pan['evaluations']<pan['cap'] for pan in raw[1]['panels'])
                report=dict(passed=assessed and relative<identity['gate'],current=pidentity['current'],response=pidentity['response'],
                    rows=rows,overrides=overrides,pure_path=str(pure_path),pure_sha256=sha(pure_path),
                    pure_value=pure['value'],native=raw,relative_error=relative)
                atomic_json(output,report);print('FM native adaptive checkpoint',relative,report['passed'],flush=True)
        reports.append(report)
    assert sources=={str(p):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=all(r['passed'] for r in reports),qualified=False,
        reports=reports,identity=identity,seconds=time.monotonic()-started,
        scope='Independent native full-panel adaptive comparison; no blanket native default-integral or XML derivative qualification'))

if __name__=='__main__':main()
