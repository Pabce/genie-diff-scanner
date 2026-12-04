#!/usr/bin/env python3
"""Bounded grouped-native per-panel refinement with independent native/GSL weights.

At most 4096 actual outgoing-density nodes and 17 fresh native calls per stage.
Each native call has a 90 s cap; receipt-checked batches resume independently.
"""
from pathlib import Path
import argparse,json,os,threading
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar'
read=lambda p:json.loads(Path(p).read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--rule',nargs=3,type=int,required=True)
    ap.add_argument('--panels',nargs='+',type=int,default=list(range(6)))
    ap.add_argument('--energy',type=float,default=1.);ap.add_argument('--scale',type=float,default=.02)
    args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    ne,nq,npole=args.rule;assert 2<=ne<=128 and 2<=nq<=128 and 4<=npole<=128
    assert args.panels and len(set(args.panels))==len(args.panels) and all(0<=k<6 for k in args.panels)
    assert np.isfinite(args.energy) and args.energy>.8 and np.isfinite(args.scale) and args.scale>0
    assert len(args.panels)*ne*nq<=4096
    prior=read(BASE/'full-total-pilot-v1/identity.json')
    for key,value in prior['environment'].items():
        if value is None:os.environ.pop(key,None)
        else:os.environ[key]=value
    proof=BASE/'full-total-continuation-v1/grouped-observer-check/summary.json';assert read(proof)['passed']
    proof_identity=read(proof.parent/'processing-identity.json');assert all(sha(p)==h for p,h in proof_identity['sources'].items())
    oldprocessing=read(BASE/'full-total-pilot-v1/processing-identity.json')
    seed=BASE/'projection-pilot-v1/0-order32-native.json';assert sha(seed)==oldprocessing['seed_sha256']
    assert all(sha(p)==h for p,h in oldprocessing['sources'].items())
    paths=[Path(p) for p in prior['files'] if p!=str(ROOT/'out/reference/coherent_ar_projection')]
    paths += [ROOT/'reference/coherent_ar_total_chart.cxx',ROOT/'out/reference/coherent-ar-total-chart-build-command.json',ROOT/'reference/coherent_ar_projection_grouped.cxx',ROOT/'out/reference/coherent-ar-projection-grouped-build-command.json',proof]
    identity=dict(sources={str(p):sha(p) for p in [Path(__file__),seed,*paths]},parent_processing_identity=sha(BASE/'full-total-pilot-v1/processing-identity.json'),rule=args.rule,panels=args.panels,energy=args.energy,scale=args.scale,batch_size=256,max_nodes=4096,max_calls=17,timeout=90,profile='C12 +14 NC full support; native phase space/GSL weights and actual native ordinary-chart densities; exact contiguous E/El groups only; no cross-energy cache reuse or native Integral')
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    else:atomic_json(ip,identity)
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR independent panel refinement active; stage/batch resumes validated',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with Slot():
            chart=DirectCampaign(out/'chart',ROOT/'out/reference/coherent_ar_total_chart',paths,genie=prior['genie'],timeout=90,native_profile=identity['profile'])
            raw=chart('AlvarezRusoTotalChart',[[args.energy,ne,nq,args.scale]])
        chartpath=out/'native-chart.json'
        if chartpath.exists():assert read(chartpath)==raw
        else:atomic_json(chartpath,raw)
        allnodes=np.asarray(raw[1]['nodes']);edges=np.asarray(raw[1]['edges']);assert len(edges)==7
        indices=np.floor(np.arange(len(allnodes))/(ne*nq)).astype(int);chosen=np.isin(indices,args.panels);nodes=allnodes[chosen];indices=indices[chosen]
        assert len(nodes)==len(args.panels)*ne*nq and np.isfinite(nodes).all() and np.all(nodes[:,3]>0)
        with Slot():native=DirectCampaign(out/'density',ROOT/'out/reference/coherent_ar_projection_grouped',paths,genie=prior['genie'],timeout=90,native_profile=identity['profile'])
        values=[]
        for start in range(0,len(nodes),256):
            rows=[[12,6,0,14,args.energy,float(el),float(co),npole,3] for el,co,_,_ in nodes[start:start+256]]
            assert chart.calls+native.calls<17
            with Slot():raw=native('AlvarezRusoProjectionGrouped',rows)
            path=out/f'density-{start:05d}.json'
            if path.exists():assert read(path)==raw
            else:atomic_json(path,raw)
            assert raw[0]['constants']==read(seed)[0]['constants'] and raw[0]['current_constants']==read(seed)[0]['current_constants']
            assert raw[0]['electroweak']==read(seed)[0]['electroweak'] and raw[0]['wrapper_constants']==read(seed)[0]['wrapper_constants']
            assert all(r['supported'] and np.isfinite(r['value']) for r in raw[1:])
            values.extend(r['value'] for r in raw[1:]);print('AR independent density checkpoint',len(values),'/',len(nodes),flush=True)
        contributions=nodes[:,3]*values
        panels=[dict(panel=k,lower=float(edges[k]),upper=float(edges[k+1]),nodes=int(sum(indices==k)),value=float(sum(contributions[indices==k]))) for k in args.panels]
        result=dict(rule=args.rule,panels=panels,value=float(sum(contributions)),nodes=len(nodes),qualified_total=False,processing_identity=sha(ip),native_chart_sha256=sha(chartpath),density_sha256={str(p):sha(p) for p in sorted(out.glob('density-*.json'))},native_new=chart.calls+native.calls,native_reused=chart.cached+native.cached)
        assert all(sha(p)==h for p,h in identity['sources'].items())
        atomic_json(out/'summary.json',result);print('AR independent panel refinement complete',result['rule'],result['value'],flush=True)
    finally:stop.set()
if __name__=='__main__':main()
