#!/usr/bin/env python3
"""Expanded native DIS/charm flavor, target, quark and support matrix."""
import argparse,fcntl,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from validate_dis_general import ROOT,GENIE,source_files,parameters,predictor,phase_check
from direct_native_campaign import DirectCampaign,sha,digest
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.assets.grv98 import load,prepare


def matrix(model):
    rows=[];currents=(1,2) if model=='CHARM' else (0,1,2)
    for a,z in ((1,1),(1,0),(2,1),(12,6),(16,8),(40,18),(56,26),(208,82)):
        t=1000000000+10000*z+10*a
        for h,count in ((2212,z),(2112,a-z)):
            if not count:continue
            m=.938272081 if h==2212 else .939565413
            for c in currents:
                for p in ((11,-11,13,-13,15,-15) if c==0 else (12,-12,14,-14,16,-16)):
                    for e,x,y in ((2.,.21,.4),(20.,.13,.61),(1e4,.35,.8)):
                        rows.append([t,h,p,c,e,x,y,0,0,0,0,m])
    for h in (2212,2112):
        m=.938272081 if h==2212 else .939565413
        for c in currents:
            for p in ((11,-11) if c==0 else (14,-14)):
                for q,sea in ((2,0),(2,1),(-2,1),(1,0),(1,1),(-1,1),(3,1),(-3,1),(4,1),(-4,1)):
                    rows.append([1000060120,h,p,c,100.,.063,.65,q,sea,0,0,m])
                for assume,nonuc in ((1,0),(0,1),(1,1)):
                    rows.append([1000180400,h,p,c,20.,.13,.61,0,0,assume,nonuc,m])
                for e,x,y in ((.01,.3,.5),(10.,0.,.5),(10.,.3,0.),(10.,1.,.5),(10.,.3,1.),(100.,1e-12,.8),(100.,.2,1e-12)):
                    rows.append([1000060120,h,p,c,e,x,y,0,0,0,0,m])
                rows.append([1000060120,h,p,c,20.,.1,.5,0,0,0,0,.83])
        rows.append([1000010010 if h==2112 else 1000000010,h,14,1,20.,.12,.6,0,0,0,0,m])
    return rows


def canonical(row,model):
    """Exact positive-species target equivalences, independently checked natively.

    QPM SF nuclear corrections distinguish A1,A2,A>2; multiplicity multiplies
    both the scaled QPM and charm terms, so it factors through max(0,a-b).
    Charm alone has only species scaling. No lepton-mass equivalence is used.
    """
    t,h,p,c,e,x,y,q,sea,assume,nonuc,m=row;a,z=(t//10)%1000,(t//10000)%1000
    n=z if h==2212 else a-z
    if n==0:return list(row),1.
    if model=='CHARM' or a==1:t=1000010010 if h==2212 else 1000000010;nref=1
    elif a==2:t=1000010020;nref=1
    else:t=1000060120;nref=6
    return [t,h,p,c,e,x,y,q,sea,assume,nonuc,m],1. if assume else n/nref


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    native=DirectCampaign(out,ROOT/'out/reference/dis_general',source_files(),genie=GENIE);grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
    paths=[Path(__file__),ROOT/'scripts/validate_dis_general.py',ROOT/'src/genie_diff_scanner/models/dis_general.py',ROOT/'src/genie_diff_scanner/models/charm_dis.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',ROOT/'src/genie_diff_scanner/models/dis_structure.py',ROOT/'src/genie_diff_scanner/assets/grv98.py']
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths};cache=out/'pure-groups';cache.mkdir(exist_ok=True);summaries=[]
    for model in ('CHARM','QPM'):
        rows=matrix(model);raw=native(model,rows);p=parameters(raw[0],model);expected=np.array([r['value'] for r in raw[1:]])
        phase_error=phase_check(rows,raw,model);groups={}
        for i,(row,native_row) in enumerate(zip(rows,raw[1:])):
            rr,scale=canonical(row,model);key=tuple(rr[:4]+rr[7:])+tuple(native_row[k] for k in ('lepton_mass','em_q2_min'))
            groups.setdefault(key,[]).append((i,rr,scale,native_row))
        actual=np.zeros_like(expected);reused=0
        for group,items in enumerate(groups.values(),1):
            indices=[i for i,r,s,n in items];batch=[r for i,r,s,n in items];scales=np.array([s for i,r,s,n in items]);meta=[raw[0]]+[n for i,r,s,n in items]
            request=dict(native_identity=native.identity_hash,sources=sources,model=model,rows=batch,scales=scales.tolist(),parameters=p,metadata=meta[0])
            file=cache/(digest(request)+'.json')
            if file.exists():
                saved=json.loads(file.read_text());assert saved['request']==request;values=np.array(saved['values']);reused+=1
            else:
                fn=predictor(grid,batch,meta,model);values=np.asarray(fn(p))*scales
                np.testing.assert_allclose(values,expected[indices],rtol=5e-10,atol=1e-28)
                atomic_json(file,dict(request=request,values=values.tolist()))
            np.testing.assert_allclose(values,expected[indices],rtol=5e-10,atol=1e-28);actual[indices]=values
            if group%10==0 or group==len(groups):
                print(f'DIS/charm domain {model}: {group}/{len(groups)} groups, {reused} pure checkpoints reused',flush=True)
                atomic_json(out/(model+'-progress.json'),dict(completed=group,total=len(groups),reused=reused))
        atomic_json(out/(model+'-fixtures.json'),dict(rows=rows,meta=raw[0],native_rows=raw[1:],standalone=actual.tolist()))
        summaries.append(dict(model=model,points=len(rows),groups=len(groups),maximum_scaled_error=float(max(abs(actual-expected)/np.maximum(abs(expected),1e-25))),phase_max_absolute_error=phase_error))
    if sources!={str(p.relative_to(ROOT)):sha(p) for p in paths}:raise RuntimeError('Processing sources changed during validation')
    atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,sources=sources,native_identity=native.identity_hash,scope='Forward differential and phase-space matrix only; no integral or tune promotion'))
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('DIS/charm domain waiting for shared slot',flush=True);time.sleep(15)
        main()
