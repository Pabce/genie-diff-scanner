#!/usr/bin/env python3
"""Fresh native XML finite differences for the six refined RES parent totals."""
import argparse,json,time
from pathlib import Path
from direct_native_campaign import sha
from validate_coherent_ar_dependencies import Slot
from validate_res_linear import ROOT,parameters,constants,check_overrides
from validate_res_linear_integrals import campaign
from qualify_res_linear import manifest,unpack,mesh_signature
from genie_diff_scanner.inventory.native import atomic_json


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--pilot',required=True,type=Path);args=ap.parse_args()
    out=args.out.resolve();pilot=args.pilot.resolve();out.mkdir(parents=True,exist_ok=True)
    complete=json.loads((pilot/'summary.json').read_text());assert complete['passed']
    old=json.loads((pilot/'processing-identity.json').read_text())
    for p,h in old['sources'].items():assert sha(p)==h
    files=[Path(__file__),ROOT/'scripts/qualify_res_linear.py',ROOT/'scripts/validate_res_linear_integrals.py']
    identity=dict(sources=old['sources']|{str(p):sha(p) for p in files},pilot_identity=sha(pilot/'processing-identity.json'),pilot_summary=sha(pilot/'summary.json'),
        native_relative_tolerance=1e-11,native_cap=1000000,fd_gate=3e-5,value_gate=2e-6,other_fractions=[1e-4,2.5e-5],width_fractions=[2.5e-6,6.25e-7],rule=old['rules'][-1],
        scope='All 47 represented XML occurrences at six recorded E3 actual RESXSec fresh totals; explicit normalized/shared-width profile; no cached spline or full tune')
    ip=out/'processing-identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity
    atomic_json(ip,identity)
    with Slot():
        import jax
        jax.config.update('jax_enable_x64',True)
        import jax.numpy as jnp
        import numpy as np
        from genie_diff_scanner.models import res_linear_integrals as model,res_linear as composition,res_weak as rs
        native=campaign(out)
    common={'parent:Normalise':1,'parent:LinearCoefficients-0':.7,'parent:LinearCoefficients-1':1.3,'rs:Wcut':1.60,'brs:Wcut':1.65,
            'integrator:gsl-max-eval':identity['native_cap'],'integrator:gsl-relative-tolerance':identity['native_relative_tolerance']}
    def checked(rows,overrides):
        raw=native('RESXSec',rows,overrides);check_overrides(raw[0],overrides)
        for row in raw[1:]:
            for child,d in zip(row['children'],row['diagnostics']):
                assert d['status']==0 and 0<=d['evaluations']<d['requested_cap']
                assert np.isfinite(d['error']) and 0<=d['error']<=max(abs(d['value'])*d['relative_tolerance']*1.05,1e-30)
                assert abs(child-d['value'])<=max(abs(child)*1e-12,1e-28)
        return raw
    reports=[]
    for current in ('CC','NC'):
        folder=out/current;folder.mkdir(exist_ok=True);wo,qo=identity['rule'];meta=json.loads((pilot/f'{current}-{wo}-{qo}.json').read_text())
        npz=pilot/f'{current}-{wo}-{qo}.npz';assert sha(npz)==meta['sha256'];rows=meta['rows'];items=meta['manifest'];counts=tuple(meta['counts'])
        with np.load(npz) as a:value,jac,coords=a['value'],a['jacobian'],a['coordinates']
        assert coords.tolist()==[i['nominal'] for i in items] and jac.shape==(len(rows),len(items)) and np.isfinite(jac).all()
        with Slot():
            raw=checked(rows,common);p=parameters(raw[0],current);assert manifest(p)==items;c=constants(raw[0]);pr,_=composition.child_parameters(p,current=current)
            signature=mesh_signature(pr,c,counts);vector=jnp.asarray(coords,dtype=jnp.float64)
            want=np.asarray([r['value'] for r in raw[1:]]);scales=np.maximum(abs(want),1e-28);assert np.max(abs(value-want)/scales)<identity['value_gate']
            fixture=dict(rows=rows,header=raw[0],manifest=items,counts=counts,mesh_signature=signature,value=value.tolist(),jacobian=jac.tolist(),source_npz=str(npz),source_npz_sha256=sha(npz))
            fp=folder/'fixture.json'
            if fp.exists():assert json.loads(fp.read_text())==fixture
            else:atomic_json(fp,fixture)
            def fn(x):
                pp=unpack(x,items)
                return jnp.stack([model.integral(pp,r[4],current=current,probe=r[3],hit=r[2],resonance=r[0],counts=counts,
                    constants=c,normalise=True,w_order=wo,q_order=qo).total for r in rows])
            compiled=jax.jit(fn)
        cursor=0;checks=[]
        while cursor<len(items):
            with Slot():
                start=time.monotonic();batch=0
                while cursor<len(items) and batch<3 and (batch==0 or time.monotonic()-start<15):
                    item=items[cursor];path=folder/f'fd-{cursor:02d}.json';scale=max(abs(item['nominal']),.1);steps=[]
                    fractions=identity['width_fractions'] if item['path'][0]=='normalization_widths' else identity['other_fractions']
                    for fraction in fractions:
                        step=fraction*scale;pair=[];pure=[]
                        for sign in (-1,1):
                            v=item['nominal']+sign*step;result=checked(rows,common|{item['key']:v});pp=parameters(result[0],current);pp0,_=composition.child_parameters(pp,current=current)
                            assert mesh_signature(pp0,c,counts)==signature
                            pair.append(np.array([r['value'] for r in result[1:]]));pure.append(np.asarray(compiled(vector.at[cursor].set(v))))
                        fd=(pair[1]-pair[0])/(2*step);err=float(np.max(abs(fd-jac[:,cursor])*scale/scales));ve=max(float(np.max(abs(a-b)/scales)) for a,b in zip(pair,pure))
                        rec=dict(step=step,native_fd=fd.tolist(),scaled_error=err,perturbed_value_error=ve,passed=bool(err<identity['fd_gate'] and ve<identity['value_gate']))
                        steps.append(rec)
                        if not rec['passed']:
                            atomic_json(folder/f'failed-{cursor:02d}-{fraction:.0e}.json',dict(item=item,steps=steps,pure=[x.tolist() for x in pure],native=[x.tolist() for x in pair],jacobian=jac[:,cursor].tolist()))
                            raise AssertionError((current,item['key'],rec))
                    record=dict(key=item['key'],column=cursor,nominal=item['nominal'],steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,cursor])))
                    if path.exists():assert json.loads(path.read_text())==record
                    else:atomic_json(path,record)
                    checks.append(record);cursor+=1;batch+=1
                    atomic_json(folder/'progress.json',dict(completed=cursor,total=len(items),last=item['key']))
                    print('RES total XML coordinate passed',current,cursor,'/',len(items),item['key'],max(s['scaled_error'] for s in steps),flush=True)
        report=dict(passed=True,current=current,rows=len(rows),coordinates=len(items),two_step_checks=2*len(items),max_native_fd=max(s['scaled_error'] for x in checks for s in x['steps']),
                    local_zero_columns=[x['key'] for x in checks if not x['nonzero_ad_count']],fixture_sha256=sha(fp))
        atomic_json(folder/'summary.json',report);reports.append(report)
    for p,h in identity['sources'].items():assert sha(p)==h
    atomic_json(out/'summary.json',dict(passed=True,scope=identity['scope'],profiles=reports,coordinates=sum(x['coordinates'] for x in reports),two_step_checks=sum(x['two_step_checks'] for x in reports),
        max_native_fd=max(x['max_native_fd'] for x in reports),processing_identity=sha(ip),native_identity=native.identity_hash,native_calls=native.calls,native_cached=native.cached))
    print('RES actual fresh-parent total XML qualification passed',flush=True)

if __name__=='__main__':main()
