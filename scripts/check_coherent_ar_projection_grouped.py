#!/usr/bin/env python3
"""Two-call actual grouped/fresh cache equivalence check, 90 s per call."""
from pathlib import Path
import json,os,threading
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar';OUT=BASE/'full-total-continuation-v1/grouped-observer-check'
read=lambda p:json.loads(Path(p).read_text())
def main():
    OUT.mkdir(exist_ok=True,parents=True);prior=read(BASE/'full-total-pilot-v1/identity.json')
    for key,value in prior['environment'].items():
        if value is None:os.environ.pop(key,None)
        else:os.environ[key]=value
    paths=[Path(p) for p in prior['files'] if p!=str(ROOT/'out/reference/coherent_ar_projection')]
    paths += [ROOT/'reference/coherent_ar_projection_grouped.cxx',ROOT/'out/reference/coherent-ar-projection-grouped-build-command.json']
    chart=BASE/'full-total-continuation-v1/panel-all-e12-q48/native-chart.json';nodes=np.asarray(read(chart)[1]['nodes']);rows=[]
    for panel in (0,3,5):
        indices=panel*12*48+6*48+np.asarray([0,8,20,36,47]);points=nodes[indices]
        for polar in (32,64):
            group=[[12,6,0,14,1.,float(el),float(co),polar,3] for el,co,_,_ in points]
            rows += group+list(reversed(group))
    # Return to the first outer group after intervening groups: it must receive
    # a fresh retained Interaction. Include below-tolerance near-equal E, exact
    # FD-like energies, and target/current/probe changes in separate groups.
    rows += rows[:5]
    for energy in (1.,1.+1e-12,1.+1e-5,1.-1e-5):
        rows += [[12,6,0,14,energy,.65,float(np.cos(theta)),32,3] for theta in (.02,.12,.5,.12)]
    for a,z,cc,probe in ((40,18,0,14),(12,6,1,-14),(12,6,0,-14)):
        rows += [[a,z,cc,probe,1.,.65,float(np.cos(theta)),32,3] for theta in (.02,.12,.5)]
    identity=dict(sources={str(p):sha(p) for p in [Path(__file__),*paths]},chart_sha256=sha(chart),rows=rows,gate=3e-7,timeout=90,call_cap=2,
        cache_contract='Only contiguous exact (A,Z,current,probe,polar_order,azimuth_order,E,El) groups reuse a retained Interaction. ARConstants, PDG and config fixed for process; no override/configuration mutation. Every changed key gets a fresh retained state. Native fLastInteraction is stable within a group; native fLastE_pi sees only exactly equal pion energies within the group. No cross-group 1e-10 reuse.')
    ip=OUT/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    else:atomic_json(ip,identity)
    stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR grouped observer equivalence active; both native vectors checkpointed',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        vectors=[];seconds=[]
        for suffix,model in (('fresh','AlvarezRusoProjection'),('grouped','AlvarezRusoProjectionGrouped')):
            binary=ROOT/'out/reference'/('coherent_ar_projection' if suffix=='fresh' else 'coherent_ar_projection_grouped')
            with Slot():
                campaign=DirectCampaign(OUT/suffix,binary,paths,genie=prior['genie'],timeout=90,native_profile=identity['cache_contract']);raw=campaign(model,rows)
            path=OUT/(suffix+'.json')
            if path.exists():assert read(path)==raw
            else:atomic_json(path,raw)
            vectors.append(raw);seconds.append(campaign.native_seconds)
        fresh,grouped=vectors
        for key in ('registry','integrator_registry','constants','current_constants','electroweak','wrapper_constants'):assert fresh[0][key]==grouped[0][key]
        assert all(a['supported'] and b['supported'] for a,b in zip(fresh[1:],grouped[1:]))
        values=np.asarray([r['value'] for r in fresh[1:]]);actual=np.asarray([r['value'] for r in grouped[1:]])
        scale=np.maximum(abs(values),np.max(abs(values))*1e-12);errors=abs(values-actual)/scale
        result=dict(passed=bool(np.max(errors)<3e-7),rows=len(rows),max_value_scaled=float(np.max(errors)),fresh_seconds=seconds[0],grouped_seconds=seconds[1],cache_contract=identity['cache_contract'],processing_identity=sha(ip),fresh_sha256=sha(OUT/'fresh.json'),grouped_sha256=sha(OUT/'grouped.json'),scope='Actual grouped/fresh native equivalence at recorded polar/Q2/order/group-boundary states; execution optimization only')
        assert all(sha(p)==h for p,h in identity['sources'].items())
        atomic_json(OUT/'summary.json',result);print('AR grouped/fresh observer check',result,flush=True);assert result['passed']
    finally:stop.set()
if __name__=='__main__':main()
