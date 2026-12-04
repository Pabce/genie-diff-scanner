#!/usr/bin/env python3
"""Fresh native two-step moving-bin coordinate checks; reuse accepted pure AD."""
from pathlib import Path
import argparse,json,threading,time
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from validate_coherent_ar_dependencies import Slot
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];read=lambda p:json.loads(Path(p).read_text())


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();pilot=a.pilot.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    summary=read(pilot/'summary.json');assert summary['passed'];pid=read(pilot/'processing-identity.json');sources=pid['sources']|{str(Path(__file__).resolve()):sha(__file__)};assert all(sha(p)==h for p,h in sources.items())
    outer,polar=pid['rules'][-1];refs=[pilot/'summary.json',pilot/'processing-identity.json',pilot/'identity.json']
    for cc in (0,1):refs +=[pilot/f'{cc}-outer{outer}-polar{polar}-{kind}.json' for kind in ('inputs','pure','native')]
    identity=dict(sources=sources,pilot_files={str(p):sha(p) for p in refs},fractions=[5e-6,2.5e-6],gate=3e-5,coordinates=pid['coordinates'],vector=pid['vector'],scales=pid['scales'],rule=[outer,polar])
    ip=out/'processing-identity.json'
    if ip.exists():assert read(ip)==identity
    atomic_json(ip,identity);stop=threading.Event()
    def pulse():
        while not stop.wait(20):print('AR finite-bin coordinate qualification waiting/running; all accepted native vectors and AD reused',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        nid=read(pilot/'identity.json');binary=ROOT/'out/reference/coherent_ar_projection';paths=[Path(p) for p in nid['files'] if Path(p)!=binary]
        with Slot():native=DirectCampaign(out,binary,paths,genie=nid['genie'],timeout=180,native_profile=nid['native_profile'])
        nodes,weights=np.polynomial.legendre.leggauss(outer);nodes=(nodes+1)/2;weights=weights/2;reports=[]
        for cc in (0,1):
            folder=out/str(cc);folder.mkdir(exist_ok=True);fine=read(pilot/f'{cc}-outer{outer}-polar{polar}-pure.json');fixture=read(pilot/f'{cc}-outer{outer}-polar{polar}-inputs.json');checks=[]
            for col,key in enumerate(identity['coordinates']):
                # At most four bounded native configurations per hold; each
                # vector is immutable immediately, then a handoff follows.
                with Slot():
                    for fraction in identity['fractions']:
                        check=folder/f'check-{col}-{fraction:.0e}.json'
                        if check.exists():r=read(check);assert r['passed'];checks.append(r);continue
                        h=identity['scales'][col]*fraction;pair=[]
                        for sign in (-1,1):
                            vector=list(identity['vector']);vector[col]+=sign*h;e,lo,hi,cl,ch=vector
                            rows=[[12,6,cc,14,e,float(lo+(hi-lo)*u),float(cl+(ch-cl)*v),polar,3] for u in nodes for v in nodes];row_weights=[float(wu*wv*(hi-lo)*(ch-cl)) for wu in weights for wv in weights]
                            path=folder/f'native-{col}-{fraction:.0e}-{sign}.json'
                            if path.exists():raw=read(path)
                            else:raw=native('AlvarezRusoProjection',rows);atomic_json(path,raw)
                            assert len(raw)==len(rows)+1 and all(r['supported'] and np.isfinite(r['value']) for r in raw[1:])
                            for field in ('constants','current_constants','wrapper_constants','electroweak','registry','integrator_registry'):assert raw[0][field]==fixture['header'][field]
                            value=float(sum(w*r['value'] for w,r in zip(row_weights,raw[1:])));atomic_json(folder/f'aggregate-{col}-{fraction:.0e}-{sign}.json',dict(vector=vector,rows=rows,weights=row_weights,value=value,native_sha256=sha(path)));pair.append(value)
                        fd=(pair[1]-pair[0])/(2*h);error=abs(fd-fine['gradient'][col])*identity['scales'][col]/abs(fine['value']);r=dict(passed=bool(error<identity['gate']),key=key,step=h,fraction=fraction,native=fd,pure=fine['gradient'][col],scaled_error=error);atomic_json(check,r);assert r['passed'],r;checks.append(r);print('AR finite-bin native coordinate passed',cc,key,fraction,error,flush=True)
            report=dict(passed=True,current='CC' if cc else 'NC',coordinates=5,checks=len(checks),max_scaled_fd=max(r['scaled_error'] for r in checks));atomic_json(folder/'summary.json',report);reports.append(report)
        assert all(sha(p)==h for p,h in sources.items()) and all(sha(p)==h for p,h in identity['pilot_files'].items());atomic_json(out/'summary.json',dict(passed=True,profiles=reports,sources=sources,native_new=native.calls,native_reused=native.cached,scope='Two stated C12 CC/NC finite lepton bins, all five energy/bound coordinates at two native central steps. Pure AD and rule refinement reused from accepted pilot; no arbitrary bin, internal-constant, native COHXSecAR total or tune claim.'))
    finally:stop.set()


if __name__=='__main__':main()
