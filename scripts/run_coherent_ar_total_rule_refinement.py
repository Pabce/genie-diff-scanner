#!/usr/bin/env python3
"""Live pure AD rule refinement, separately from native density/FD closure."""
from pathlib import Path
import argparse,json,subprocess,sys
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1'
read=lambda p:json.loads(Path(p).read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--axis',required=True,choices=['energy','transfer','polar']);args=ap.parse_args()
    out=BASE/('pure-rule-'+args.axis+'-v1');out.mkdir(exist_ok=True)
    runner=ROOT/'scripts/run_coherent_ar_total_refinement_isolated.py'
    selected=[BASE/f'selected-fixtures/panel-{k}.json' for k in range(6)]
    identity=dict(sources={str(p):sha(p) for p in [Path(__file__),runner,*selected]},axis=args.axis,value_gate=3e-6,derivative_gate=3e-6,timeout_per_panel=180,call_cap=6,scope='Pure numerical refinement only; derivatives of explicit live complete support; independent native selected-node and E-FD proofs are separate')
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    else:atomic_json(ip,identity)
    for k,source in enumerate(selected):
        fixture=read(source);fixture['expected_value']=None;fixture['purpose']='pure numerical rule refinement';fixture['rule_axis']=args.axis
        if args.axis=='energy':fixture['energy_orders']=[24,24,24,48,24,24,2,2,2]
        elif args.axis=='transfer':fixture['transfer_order']=24
        else:fixture['polar_order']=64
        fp=out/f'panel-{k}-fixture.json'
        if fp.exists():assert read(fp)==fixture
        else:atomic_json(fp,fixture)
        command=[sys.executable,'-u',str(runner),'--out',str(out/f'panel-{k}'),'--fixture',str(fp),'--mode','jvp','--timeout','180']
        print('AR pure rule refinement',args.axis,'panel',k,flush=True);subprocess.run(command,check=True)
    reference=[read(BASE/f'isolated-selected-v1/panel-{k}/jvp-result.json') for k in range(6)]
    actual=[read(out/f'panel-{k}/jvp-result.json') for k in range(6)]
    scale=abs(sum(r['value'] for r in reference));vd=sum(abs(a['value']-r['value']) for a,r in zip(actual,reference))/scale;gd=sum(abs(a['energy_derivative']-r['energy_derivative']) for a,r in zip(actual,reference))/scale
    assert all(sha(p)==h for p,h in identity['sources'].items())
    result=dict(passed=max(vd,gd)<3e-6,axis=args.axis,value_sum_absolute_panel_difference_scaled=vd,energy_derivative_sum_absolute_panel_difference_scaled=gd,selected_value=sum(r['value'] for r in reference),refined_value=sum(r['value'] for r in actual),selected_energy_derivative=sum(r['energy_derivative'] for r in reference),refined_energy_derivative=sum(r['energy_derivative'] for r in actual),result_hashes={str(p):sha(p) for p in [*[out/f'panel-{k}/jvp-result.json' for k in range(6)],*[BASE/f'isolated-selected-v1/panel-{k}/jvp-result.json' for k in range(6)]]},processing_identity=sha(ip),qualified_total=False)
    atomic_json(out/'summary.json',result);print('AR pure rule refinement summary',args.axis,vd,gd,result['passed'],flush=True)
if __name__=='__main__':main()
