#!/usr/bin/env python3
"""Two-step original-native E differences over the complete perturbed support.

Eight resumable native stages, each <=2880 outgoing nodes, <=17 calls, 90 s
per call. Group keys never span the perturbed incident energies.
"""
from pathlib import Path
import argparse,json,subprocess,sys
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1'
read=lambda p:json.loads(Path(p).read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--steps',nargs='+',type=float,default=[2e-5,1e-5]);args=ap.parse_args();assert args.steps==[2e-5,1e-5]
    out=BASE/'native-energy-fd-v1';out.mkdir(parents=True,exist_ok=True);runner=ROOT/'scripts/refine_coherent_ar_total_panels_grouped.py';selection=BASE/'selected-fixtures/selection.json'
    identity=dict(sources={str(p):sha(p) for p in [Path(__file__),runner,selection]},steps=args.steps,selected_energy=1.,fd_gate=3e-5,step_gate=3e-6,maximum_density_nodes=16128,profile='Actual original constants and native density; independent native full perturbed support and weights; exact contiguous groups, fresh processes across energies; physical E derivative only')
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    else:atomic_json(ip,identity)
    totals={}
    for step in args.steps:
        for sign in (-1,1):
            energy=1+sign*step;label=f'h{step:.0e}-s{sign:+d}';parts=[]
            for name,rule,panels in [('nonres',[12,48,32],[0,1,2,4,5]),('resonance',[24,48,32],[3])]:
                stage=out/label/name
                print('AR native full-support energy FD stage',label,name,'E',repr(energy),flush=True)
                command=[sys.executable,'-u',str(runner),'--out',str(stage),'--rule',*map(str,rule),'--panels',*map(str,panels),'--energy',repr(energy)]
                subprocess.run(command,check=True)
                data=read(stage/'summary.json');assert sha(stage/'processing-identity.json')==data['processing_identity'];parts.extend(data['panels'])
            assert sorted(p['panel'] for p in parts)==list(range(6)) and sum(p['nodes'] for p in parts)==4032
            result=dict(energy=energy,value=sum(p['value'] for p in parts),panels=parts,summary_hashes={str(out/label/n/'summary.json'):sha(out/label/n/'summary.json') for n in ('nonres','resonance')})
            atomic_json(out/(label+'-total.json'),result);totals[(step,sign)]=result['value']
    adpaths=[BASE/f'isolated-selected-v1/panel-{k}/jvp-result.json' for k in range(6)]
    assert all(p.exists() for p in adpaths),'All FD science saved; selected isolated JVP assembly is pending. Resume when ready.'
    ad=sum(read(p)['energy_derivative'] for p in adpaths);nominal=read(selection)['value']
    checks=[]
    for step in args.steps:
        fd=(totals[(step,1)]-totals[(step,-1)])/(2*step);scaled=abs(fd-ad)/abs(nominal)
        checks.append(dict(step=step,native_energy_derivative=fd,pure_energy_derivative=ad,value_scaled_error=scaled,passed=scaled<identity['fd_gate']))
    consistency=abs(checks[0]['native_energy_derivative']-checks[1]['native_energy_derivative'])/abs(nominal)
    assert all(sha(p)==h for p,h in identity['sources'].items())
    result=dict(passed=all(c['passed'] for c in checks) and consistency<identity['step_gate'],checks=checks,step_value_scaled_difference=consistency,processing_identity=sha(ip),ad_hashes={str(p):sha(p) for p in adpaths},qualified_total=False,scope=identity['profile'])
    atomic_json(out/'summary.json',result);print('AR full-support native E FD summary',result,flush=True)
if __name__=='__main__':main()
