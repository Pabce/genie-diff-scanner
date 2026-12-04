#!/usr/bin/env python3
"""Native targets/flavors/quark branches with checkpointed exact batching."""
import argparse
import fcntl
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from validate_dis_structure import ROOT,GENIE,source_files,parameters,predictor
from direct_native_campaign import DirectCampaign,sha,digest
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.assets.grv98 import load,prepare


def canonical(row):
    """Exact batching equivalences of the source SF layer, verified by native rows.

    No flavor mass enters this layer; only sign/current. For positive hit count,
    target A enters through the free/deuterium/A>2 nuclear-factor branches.
    Species multiplicity belongs to the later cross-section layer, not here.
    """
    t,h,p,c,x,q,quark,sea,assume,nonuc,mass=row
    a,z=(t//10)%1000,(t//10000)%1000
    count=z if h==2212 else a-z
    if count>0:t=(1000010010 if h==2212 else 1000000010) if a==1 else 1000010020 if a==2 else 1000060120
    p=11 if c==0 else 14 if p>0 else -14
    return [t,h,p,c,x,q,quark,sea,0,int(bool(assume or nonuc)),mass]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);cache=out/'pure-groups';cache.mkdir(exist_ok=True)
    native=DirectCampaign(out,ROOT/'out/reference/dis_structure',source_files(),genie=GENIE)
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
    rows=[]
    targets=[(1,1),(1,0),(2,1),(12,6),(16,8),(40,18),(56,26),(208,82)]
    for a,z in targets:
        t=1000000000+z*10000+a*10
        for h,count in [(2212,z),(2112,a-z)]:
            if not count:continue
            for c in range(3):
                probes=(11,-11,13,-13,15,-15) if c==0 else (12,-12,14,-14,16,-16)
                for p in probes:
                    for x,q in ((.21,.2),(.063,11.)):
                        rows.append([t,h,p,c,x,q,0,0,0,0,.938272081 if h==2212 else .939565413])
    choices=((2,0),(2,1),(-2,1),(1,0),(1,1),(-1,1),(3,1),(-3,1),(4,1),(-4,1))
    for h in (2212,2112):
        mass=.938272081 if h==2212 else .939565413
        for c in range(3):
            for p in ((11,-11) if c==0 else (14,-14)):
                for quark,sea in choices:rows.append([1000060120,h,p,c,.063,11.,quark,sea,0,0,mass])
                for assume,nonuc in ((1,0),(0,1),(1,1)):
                    rows.append([1000060120,h,p,c,.21,1.7,0,0,assume,nonuc,mass])
                for x,q in ((1e-12,.8),(1e-9,.80001),(.75,1.),(1.,3.),(.19,1e9)):
                    rows.append([1000060120,h,p,c,x,q,0,0,0,0,mass])
                rows.append([1000060120,h,p,c,.12,7.,0,0,0,0,.83])
        # Missing species return the native zero structure functions.
        rows.append([1000010010 if h==2112 else 1000000010,h,14,1,.2,2.,0,0,0,0,mass])
    sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'scripts/validate_dis_structure.py',ROOT/'src/genie_diff_scanner/models/dis_structure.py',ROOT/'src/genie_diff_scanner/assets/grv98.py',ROOT/'src/genie_diff_scanner/models/dis_em.py']}
    summaries=[]
    for model in ('BY','QPM'):
        raw=native(model,rows);meta=raw[0];p=parameters(meta,model);expected=np.array([r['values'] for r in raw[1:]])
        groups={}
        for i,row in enumerate(rows):
            c=canonical(row);key=tuple(c[:4]+c[6:]);groups.setdefault(key,[]).append((i,c))
        value=np.zeros_like(expected);reused=0
        for number,items in enumerate(groups.values(),1):
            indices=[i for i,r in items];batch=[r for i,r in items]
            request=dict(source=sources,native_identity=native.identity_hash,model=model,parameters=p,rows=batch,meta=meta)
            key=digest(request);saved=cache/(key+'.json')
            if saved.exists():
                receipt=json.loads(saved.read_text());assert receipt['request']==request
                actual=np.array(receipt['values']);reused+=1
            else:
                fn=predictor(grid,batch,meta,model);actual=np.asarray(fn(p))
                np.testing.assert_allclose(actual,expected[indices],rtol=3e-11,atol=3e-13)
                atomic_json(saved,dict(request=request,values=actual.tolist()))
            np.testing.assert_allclose(actual,expected[indices],rtol=3e-11,atol=3e-13)
            value[indices]=actual
            if number%10==0 or number==len(groups):
                print(f'DIS domain {model}: {number}/{len(groups)} exact groups, {reused} reused',flush=True)
                atomic_json(out/(model+'-progress.json'),dict(groups_completed=number,total_groups=len(groups),reused=reused))
        summary=dict(model=model,points=len(rows),groups=len(groups),max_absolute_error=float(np.max(abs(value-expected))),
                     max_scaled_error=float(np.max(abs(value-expected)/np.maximum(abs(expected),1e-10))))
        atomic_json(out/(model+'-fixtures.json'),dict(rows=rows,meta=meta,native=expected.tolist(),standalone=value.tolist()))
        summaries.append(summary)
    atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,source_sha256=sources,native_identity=native.identity_hash,
        scope='Forward structure functions: target branches, all charged and neutrino flavors/signs, quark selections, flags, clamps and off-shell hit mass. No cross-section/integral promotion.'))
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    print('Waiting for DIS structure domain compute slot',flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
