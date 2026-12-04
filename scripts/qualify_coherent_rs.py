#!/usr/bin/env python3
"""All three RS XML columns at two native FD steps, point and xy integrals."""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from validate_coherent_rs import campaign,inputs,reuse_native
from validate_mec_empirical_reweight import Slot
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models import coherent_rs as m
from archive_mec_native import compact
ROOT=Path(__file__).resolve().parents[1]


def compact_completed(native):
    # Called inside the campaign's acquired slot, bounded to one completed
    # native request's files. Canonical cache blobs/receipts stay unchanged.
    manifest=native.output/'raw-archive.json';records=json.loads(manifest.read_text()) if manifest.exists() else {}
    for receipt in sorted(native.cache.glob('*.json')):
        data=json.loads(receipt.read_text())
        attempt=native.output/data['attempt']
        for name in ('input.txt','native.jsonl','stdout.log'):
            path=attempt/name
            if path.exists():compact(path,native.output,manifest,records)
    print('RS native raw evidence archived:',len(records),'verified files',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--reuse',type=Path);args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    pilot=json.loads((args.pilot/'summary.json').read_text());assert pilot['passed']
    fixture=json.loads((args.pilot/'fixture.json').read_text());header=fixture['header'];p,table,c=inputs(header)
    files=[Path(__file__),ROOT/'scripts/validate_coherent_rs.py',ROOT/'src/genie_diff_scanner/models/coherent_rs.py',ROOT/'reference/coherent_rs.cxx',args.pilot/'summary.json',args.pilot/'fixture.json']
    sources={str(path.resolve()):sha(path) for path in files};processing=dict(sources=sources,steps={key:([5e-5,1.25e-5] if key=='COH-Ro' else [2e-4,5e-5]) for key in m.PARAMETER_KEYS},gate=2e-6,rule=dict(y_order=12,x_order=16,x_panels=8),scope='Original RS 3 active XML coordinates, each three point and three full xy integral outputs')
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==processing
    atomic_json(ip,processing);(out/'qualifier-source.py').write_bytes(Path(__file__).read_bytes())
    cases=pilot['totals'];native_rows=[];segments=[]
    with Slot():
        native=campaign(out);reuse_native(native,args.reuse)
        for case in cases:native_rows.append(case['row'])
        for case in cases:
            opts={k:v for k,v in case['options'].items() if k!='mass_number'}
            nd=m.nodes(case['row'][3],table=table,constants=c,y_order=12,x_order=16,**opts)
            x,y,w=map(np.asarray,nd[:3]);active=w!=0;x,y,w=x[active],y[active],w[active]
            start=len(native_rows);native_rows.extend(case['row'][:4]+[float(xx),float(yy),0] for xx,yy in zip(x,y))
            segments.append((start,len(native_rows),w))
        def function(par):
            points=[m.density(par,*case['row'][3:6],table=table,constants=c,**case['options']).value for case in cases]
            totals=[m.integral(par,case['row'][3],table=table,constants=c,y_order=12,x_order=16,**case['options']).value for case in cases]
            return jnp.stack(points+totals)
        function=jax.jit(function);nominal=np.asarray(function(p));jac=jax.jit(jax.jacfwd(function))(p)
        ad={k:np.asarray(v) for k,v in jac.items()}
        atomic_json(out/'nominal.json',dict(values=nominal.tolist(),jacobian={k:v.tolist() for k,v in ad.items()},native_rows=len(native_rows),parameters={k:float(v) for k,v in p.items()}))
        def project(raw):
            values=np.asarray([r['value'] for r in raw[1:]],float)
            return np.asarray(list(values[:len(cases)])+[float(np.dot(values[a:b],w)) for a,b,w in segments])
        raw=native('ReinSehgal',native_rows)
        np.testing.assert_allclose(project(raw),nominal,rtol=2e-11,atol=1e-27)
        compact_completed(native)
        print('RS all-XML nominal native point/integral projection passed',flush=True)
    checks=[];started=time.monotonic()
    for key in m.PARAMETER_KEYS:
        with Slot():
            assert sources=={str(path.resolve()):sha(path) for path in files},'Source changed during campaign'
            for fraction in processing['steps'][key]:
                h=max(abs(float(p[key])),.1)*fraction;forward=[]
                for sign in (-1,1):
                    value=float(p[key])+sign*h;changed=dict(p,**{key:jnp.asarray(value,dtype=jnp.float64)})
                    raw=native('ReinSehgal',native_rows,{'model::'+key:value})
                    assert raw[0]['registry'][key]['value']==value
                    actual=project(raw);np.testing.assert_allclose(actual,np.asarray(function(changed)),rtol=2e-11,atol=1e-27);forward.append(actual)
                    compact_completed(native)
                fd=(forward[1]-forward[0])/(2*h);error=abs(fd-ad[key])*max(abs(float(p[key])),.1)/np.maximum(abs(nominal),1e-28)
                record=dict(key=key,step=h,native_fd=fd.tolist(),ad=ad[key].tolist(),scaled_error=error.tolist(),maximum_scaled_error=float(max(error)))
                checks.append(record);atomic_json(out/'progress.json',checks);assert max(error)<processing['gate'],record
                print('RS XML',key,'step',h,'max scaled error',max(error),flush=True)
    if args.reuse is not None:
        previous=json.loads((args.reuse/'progress.json').read_text())
        failed=[row for row in previous if row['key']=='COH-Ro' and row['maximum_scaled_error']>=processing['gate']]
        if failed:
            coarse=failed[-1];fine=[row for row in checks if row['key']=='COH-Ro']
            ratio1=coarse['maximum_scaled_error']/fine[0]['maximum_scaled_error'];ratio2=fine[0]['maximum_scaled_error']/fine[1]['maximum_scaled_error']
            assert ratio1>8 and ratio2>8,(ratio1,ratio2)
            atomic_json(out/'ro-fd-curvature.json',dict(passed=True,coarse=coarse,fine=fine,error_reduction_factors=[ratio1,ratio2],model_and_gate_unchanged=True,previous_progress_sha256=sha(args.reuse/'progress.json'),interpretation='Central-FD truncation converges with factor4 step reductions at unchanged geometry; all perturbed native forward integrals match pure values.'))
    assert sources=={str(path.resolve()):sha(path) for path in files}
    atomic_json(out/'summary.json',dict(passed=True,checks=checks,parameters=3,point_outputs=len(cases),integral_outputs=len(cases),new_native=native.calls,reused_native=native.cached,seconds=time.monotonic()-started,processing=processing))
    print('RS all-active XML qualification passed',flush=True)
if __name__=='__main__':main()
