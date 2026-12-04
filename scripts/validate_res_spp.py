#!/usr/bin/env python3
"""Resolve legacy SPP construction and predicate behavior before physics promotion."""
import argparse
import fcntl
import json
import os
import jax
jax.config.update("jax_enable_x64",True)
import numpy as np
from genie_diff_scanner.models import res_spp as spp
from pathlib import Path
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign, sha
ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))

def source_closure():
    paths=[ROOT/'reference/res_spp.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/res-spp-build-command.json']
    for name in ('ReinSehgalSPPPXSec','ReinSehgalSPPXSec','ReinSehgalRESPXSec','ReinSehgalRESXSecWithCache','ReinSehgalRESXSecFast','ReinSehgalRESXSecWithCacheFast','RSHelicityAmplModelCC','RSHelicityAmplModelNCp','RSHelicityAmplModelNCn','RSHelicityAmpl','FKR'):
        paths.extend((GENIE/'src/Physics/Resonance/XSection').glob(name+'.*'))
    paths.extend(GENIE/'src'/p for p in ('Framework/Interaction/SppChannel.h','Framework/Interaction/KPhaseSpace.cxx','Framework/Interaction/ProcessInfo.cxx','Framework/ParticleData/BaryonResUtils.cxx','Framework/ParticleData/BaryonResList.cxx','Framework/Utils/BWFunc.cxx','Framework/Utils/KineUtils.cxx','Framework/Conventions/Constants.h','Framework/EventGen/XSecAlgorithmI.cxx','Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/AlgConfigPool.cxx','Framework/Utils/XmlParserUtils.cxx','Framework/Utils/TuneId.cxx','Framework/Numerical/Spline.cxx'))
    return paths

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    build=json.loads((ROOT/'out/reference/res-spp-build-receipt.json').read_text());assert build['source_sha256']==sha(ROOT/'reference/res_spp.cxx') and build['binary_sha256']==sha(ROOT/'out/reference/res_spp')
    native=DirectCampaign(out,ROOT/'out/reference/res_spp',source_closure(),genie=GENIE,native_profile='legacy_SPP_explicit_child_selector_and_per_row_skip_bits')
    failure=out/'default-construction.json'
    if not failure.exists():
        try:native('Default',[[1,0,0,14,5.,1.3,.2]])
        except RuntimeError as exc:
            attempts=list((out/'cache').glob('*-attempt-*'));attempt=max(attempts,key=lambda p:p.stat().st_mtime_ns);log=attempt/'stdout.log'
            text=log.read_text();assert 'UsePauliBlockingForRES' in text
            atomic_json(failure,dict(state='unresolved_native_configuration',error=str(exc),log=str(log.relative_to(out)),log_sha256=sha(log),native_identity_hash=native.identity_hash))
        else:raise AssertionError('Advertised Default unexpectedly resolved; review source diagnosis')
    saved=json.loads(failure.read_text());assert saved['native_identity_hash']==native.identity_hash and sha(out/saved['log'])==saved['log_sha256']
    rows=[]
    for channel in range(1,15):
        for flavor in (12,14,16):
            for res in (-1,0,1):
                for skip in range(4):rows.append([channel,res,skip,flavor if channel<=7 else -flavor,20. if flavor==16 else 5.,1.3,.2])
    data=native('ChildNoPauli',rows);checks=[]
    for row,result in zip(rows,data[1:]):
        channel,res,skip,probe,e,w,q=row
        assert result['channel']==channel and result['parent_valid_process']
        assert result['parent_valid_kinematics']==bool(skip&2)
        assert result['child_valid_process']==bool(skip&1)
        if skip!=3:assert result['value']==0,(row,result)
        checks.append(dict(row=row,**result))
    atomic_json(out/'predicate-fixtures.json',dict(meta=data[0],checks=checks))
    composition=[];diagnostic=[row for row in rows if row[2]==3]
    child={(row[0],row[3],row[1]):r['value'] for row,r in zip(rows,data[1:]) if row[2]==3 and row[1]>=0}
    for selected_list,names in [((0,1),'P33(1232),S11(1535)'),((0,0,1),'P33(1232),P33(1232),S11(1535)'),((0,),'P33(1232)')]:
        result=native('ChildNoPauli',diagnostic,{'ResonanceNameList':names});comp_checks=[]
        for row,record in zip(diagnostic,result[1:]):
            ch,res,skip,probe,e,w,q=row;values=np.zeros(18)
            for r in (0,1):values[r]=child[ch,probe,r]
            value=float(spp.compose(values,data[0]['branching_ratios'],channel=ch,resonances=selected_list,selected_resonance=None if res<0 else res))
            np.testing.assert_allclose(value,record['value'],rtol=5e-14,atol=1e-28)
            comp_checks.append(dict(row=row,native=record['value'],standalone=value))
        composition.append(dict(resonances=selected_list,xml_names=names,checks=comp_checks))
        atomic_json(out/'composition-progress.json',composition)
        print(f'Legacy SPP diagnostic composition passed list {names}',flush=True)

    atomic_json(out/'summary.json',dict(state='predicate_audit_passed',rows=len(rows),no_skip_rows=sum(r[2]==0 for r in rows),diagnostic_skip_both_rows=sum(r[2]==3 for r in rows),
        native_identity_hash=native.identity_hash,fresh_native_calls=native.calls,reused_native_calls=native.cached,diagnostic_composition_cases=sum(len(c['checks']) for c in composition),composition_source_sha256=sha(ROOT/'src/genie_diff_scanner/models/res_spp.py'),
        advertised_default='unresolved: selected RS/Default first fails required UsePauliBlockingForRES; XSec-Integrator also absent',explicit_child_no_pauli='No-skip SPP state fails generic kinematic check and RS child process check; positive skip-both result is diagnostic only',full_P14_complete=False))
    print(f'Legacy SPP predicate audit passed {len(rows)} rows',flush=True)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('Legacy SPP predicate audit waiting for shared lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
