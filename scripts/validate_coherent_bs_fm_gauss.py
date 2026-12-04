#!/usr/bin/env python3
"""Compare a separate native Gaussian observer to stored pure FM rules."""
from pathlib import Path
import argparse, json, time
from direct_native_campaign import DirectCampaign, sha
from validate_coherent_bs_fm import NATIVE_SOURCES
from validate_mec_empirical_reweight import Slot
from genie_diff_scanner.inventory.native import atomic_json

ROOT = Path(__file__).resolve().parents[1]
GENIE = Path('/Users/pbarham/opt/genie-dev')

def campaign(out):
    native_sources = [ROOT/'reference/coherent_bs_fm_gauss.cxx',ROOT/'reference/catalogue_json.h',
        ROOT/'out/reference/coherent-bs-fm-gauss-build-command.json']+[GENIE/'src'/p for p in NATIVE_SOURCES]
    return DirectCampaign(out,ROOT/'out/reference/coherent_bs_fm_gauss',native_sources,genie=GENIE,
        timeout=180,native_profile='FM_Q2_y_t_native_Gauss_full_live_panels;five_controls;explicit_signed_values;point_density_projection_not_default_Integral')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--pure-dir',required=True,type=Path,nargs='+')
    parser.add_argument('--order',type=int,default=16)
    args = parser.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    paths=[Path(__file__),ROOT/'reference/coherent_bs_fm_gauss.cxx',ROOT/'scripts/validate_coherent_bs_fm.py']
    paths += [ROOT/'src/genie_diff_scanner/models'/p for p in ('coherent_bs_fm.py','coherent_bs_fm_integrals.py','coherent_bs.py','coherent_bs_integrals.py','coherent_rs.py','mec_map_roots.py')]
    sources={str(p):sha(p) for p in paths}
    identity=dict(sources=sources,pure_directories=[str(p.resolve()) for p in args.pure_dir],order=args.order,gate=3e-10)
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
                rows=[[1000060120,14,int(pidentity['current']=='CC'),3.,args.order,args.order,2]]
                overrides={'model::COH-UseRSPionXSec':pidentity['response']}
                print('FM native Gaussian projection',pidentity['current'],pidentity['response'],args.order,flush=True)
                raw=native('BergerSehgalFM',rows,overrides)
                for key,value in pure['parameters'].items():
                    consumer,name=('integrator_registry',key.split('::')[1]) if '::' in key else ('registry',key)
                    assert raw[0][consumer][name]['value']==value
                relative=abs(raw[1]['value']-pure['value'])/abs(pure['value'])
                report=dict(passed=relative<identity['gate'],current=pidentity['current'],response=pidentity['response'],
                    rows=rows,overrides=overrides,pure_path=str(pure_path),pure_sha256=sha(pure_path),
                    pure_value=pure['value'],native=raw,relative_error=relative)
                atomic_json(output,report);print('FM native projection checkpoint',relative,report['passed'],flush=True)
        reports.append(report)
    assert sources=={str(p):sha(p) for p in paths}
    atomic_json(out/'summary.json',dict(passed=all(r['passed'] for r in reports),qualified=False,
        reports=reports,identity=identity,seconds=time.monotonic()-started,
        scope='Native point projection of explicit fixed rules; no native XML derivative qualification yet'))

if __name__=='__main__':main()
