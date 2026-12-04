#!/usr/bin/env python3
"""Checkpointed native free LS COM density, XML derivatives and total checks."""
from __future__ import annotations
import argparse,fcntl,gzip,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.free_weak import cc_parameter_keys,weak_q2_limits,q2_integral
from genie_diff_scanner.models.free_weak_com import com_kinematics,com_differential,com_total
ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');t.replace(p)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native XML/PDG overrides')
    build=json.loads((ROOT/'out/reference/free-weak-com-build-receipt.json').read_text())
    if build['source_sha256']!=sha(ROOT/'reference/free_weak_com.cxx') or build['binary_sha256']!=sha(ROOT/'out/reference/free_weak_com'):raise RuntimeError('Rebuild COM reference: binary/source receipt mismatch')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);cache=out/'cache';cache.mkdir(exist_ok=True)
    if (out/'summary.json').exists():
        runs=out/'runs';runs.mkdir(exist_ok=True);(runs/f'before-{time.time_ns()}.json').write_bytes((out/'summary.json').read_bytes())
    paths=[ROOT/'out/reference/free_weak_com',ROOT/'reference/free_weak_com.cxx',ROOT/'reference/catalogue_json.h']
    paths+=list((GENIE/'src/Physics/QuasiElastic/XSection').glob('*.cxx'))
    paths+=list((GENIE/'config').glob('*.xml'))+list((GENIE/'config/G21_11a').rglob('*.xml'))+list((GENIE/'lib').glob('*.dylib'))
    paths+=[GENIE/p for p in ('src/Framework/Conventions/Constants.h','src/Framework/Conventions/Controls.h','src/Framework/Interaction/KPhaseSpace.cxx','src/Framework/Utils/KineUtils.cxx','src/Framework/Algorithm/Algorithm.cxx','src/Framework/Algorithm/Algorithm.icc','src/Physics/NuclearState/NuclearModelI.cxx','data/evgen/catalogues/pdg/genie_pdg_table.txt')]
    prior=json.loads((ROOT/'audit/full-port-execution-2026-10-31/weak/log-qualified/summary.json').read_text())
    loaded=prior['models'][0]['native_metadata']['loaded_images'];paths += [Path(p) for p in loaded if Path(p).is_file()]
    identity={'genie_commit':subprocess.check_output(['git','-C',str(GENIE),'rev-parse','HEAD'],text=True).strip(),'files':{str(p):sha(p) for p in sorted(set(paths)) if p.is_file()},'version':1}
    if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':raise RuntimeError('Reference drift')
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();atomic(out/f'identity-{identity_hash}.json',identity);atomic(out/'identity.json',identity)
    lock=(ROOT/'out/full-port-heavy.lock').open('a+');waiting=time.monotonic()
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            if time.monotonic()-waiting>=15:
                print('COM validation waiting for shared compute lock; native cache preserved',flush=True);waiting=time.monotonic()
            time.sleep(1.)
    lock.seek(0);lock.truncate();lock.write(json.dumps({'pid':os.getpid(),'owner':'p10_form_factors','work':'free weak COM validation'}));lock.flush()
    started=time.monotonic();calls=0;native_seconds=0.;last_progress=started
    print('Acquired compute lock: free weak COM pilot' if args.pilot else 'Acquired compute lock: free weak COM full XML check',flush=True)
    def native(rows,overrides=None,tolerance=1e-10):
        nonlocal calls,native_seconds,last_progress
        request=json.loads(json.dumps({'identity':identity_hash,'rows':rows,'overrides':overrides or {},'tolerance':tolerance}))
        key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest();meta=cache/(key+'.json');data=cache/(key+'.json.gz')
        if meta.exists() and data.exists():
            r=json.loads(meta.read_text());rp=cache/r['request_file']
            if sha(rp)!=r['request_sha256'] or json.loads(gzip.decompress(rp.read_bytes()))!=request or sha(data)!=r['output_sha256']:raise RuntimeError('Invalid native checkpoint')
            return json.loads(gzip.decompress(data.read_bytes()))
        inp=cache/(key+'.txt');raw=cache/(key+'.partial.jsonl');log=cache/(key+'.log');inp.write_text(''.join(' '.join(map(str,r))+'\n' for r in rows))
        if raw.exists():raw.rename(cache/(key+f'.incomplete-{time.time_ns()}.jsonl'))
        env=dict(os.environ,GENIE=str(GENIE))
        for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE'):env.pop(k,None)
        command=[str(ROOT/'out/reference/free_weak_com'),str(inp),str(raw),str(tolerance)]+[f'{k}={v}' for k,v in sorted((overrides or {}).items())]
        begin=time.monotonic()
        with log.open('w') as f:subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
        elapsed=time.monotonic()-begin;native_seconds+=elapsed
        parsed=[json.loads(x) for x in raw.read_text().splitlines()]
        if len(parsed)!=len(rows)+1 or not all(np.isfinite(r['value']) for r in parsed[1:]):raise RuntimeError('Invalid native output')
        # A native numerical warning is evidence, not discarded success noise.
        warnings=[s for s in log.read_text().splitlines() if any(x in s.lower() for x in ('tolerance not','failed to converge','maxpoints','maximum number','error in <'))]
        data.write_bytes(gzip.compress(json.dumps(parsed).encode(),mtime=0));rp=cache/(key+'.request.json.gz');rp.write_bytes(gzip.compress(json.dumps(request,sort_keys=True).encode(),mtime=0))
        atomic(meta,{'request_file':rp.name,'request_sha256':sha(rp),'output_sha256':sha(data),'elapsed_seconds':elapsed,'command':command,'warnings':warnings})
        raw.unlink();inp.unlink();log.unlink();calls+=1
        if calls%8==0 or time.monotonic()-last_progress>15:
            print(f'COM progress {calls} fresh native vectors, {time.monotonic()-started:.1f}s',flush=True);last_progress=time.monotonic()
        return parsed
    meta=native([(14,5.,.5,0.,0)])[0];m=meta['masses'];keys=cc_parameter_keys()
    p={k:float(v['value']) for r in ('elastic_registry','axial_registry','registry') for k,v in meta[r].items() if k in keys}
    if set(p)!=set(keys):raise RuntimeError('Active XML closure incomplete')
    def opts(probe):
        hit=2112 if probe>0 else 2212
        return dict(probe_pdg=probe,hit_pdg=hit,initial_mass=m[str(hit)],final_mass=m[str(2212 if hit==2112 else 2112)],lepton_mass=m[str(abs(probe)-1)],gf=meta['GF'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min'])
    probes=(12,-12,14,-14,16,-16);rows=[];groups=[];bins=[]
    for probe in probes:
        op=opts(probe);mi,mf,ml=(op[k] for k in ('initial_mass','final_mass','lepton_mass'));start=len(rows)
        threshold=max(0.,((mf+ml)**2-mi*mi)/(2*mi))
        energies=[.05,.5,3.,5.,20.]
        if threshold>0:energies += [.99*threshold,1.001*threshold]
        for e in energies:
            for c in (-1+1e-7,-.2,.6,1-1e-7):rows.append((probe,e,c,.73,0))
        for e in (5.,20.):
            low,high,_=map(float,weak_q2_limits(e,mi,mf,ml,q2_min=meta['q2_min']))
            kine=com_kinematics(e,0.,mi,mf,ml);a=float(kine.q2);b=float(kine.abs_dq2_dcosine)
            ccut=(a-low)/b
            if low==meta['q2_min'] and -1+1e-7<ccut<1-1e-7:
                for delta in (-1e-7,1e-7):rows.append((probe,e,ccut+delta,1.3,0))
            for order in (32,64):
                x,w=np.polynomial.legendre.leggauss(order);span=np.log(high/low);q=low*np.exp(.5*span*(x+1));weights=.5*span*w*q*2*np.pi/b;bstart=len(rows)
                rows.extend((probe,e,float((a-v)/b),0.,0) for v in q)
                bins.append({'probe':probe,'energy':e,'order':order,'first':bstart,'last':len(rows),'weights':weights.tolist()})
        groups.append((probe,start,len(rows)))
    data=native(rows);reference=np.array([r['value'] for r in data[1:]])
    def evaluate(par):
        return jnp.concatenate([com_differential(par,jnp.array([r[1] for r in rows[first:last]]),jnp.array([r[2] for r in rows[first:last]]),**opts(probe)) for probe,first,last in groups])
    fn=jax.jit(evaluate);values=np.asarray(fn(p))
    np.testing.assert_allclose(values,reference,rtol=2e-10,atol=1e-24)
    bins_native=np.array([np.dot(b['weights'],reference[b['first']:b['last']]) for b in bins])
    totals_rows=[]
    for probe in probes:
        op=opts(probe);mi,mf,ml=(op[k] for k in ('initial_mass','final_mass','lepton_mass'));threshold=max(0.,((mf+ml)**2-mi*mi)/(2*mi))
        energies=[.05,.5,3.,5.,20.]+([.99*threshold,1.001*threshold] if threshold>0 else [])
        totals_rows.extend((probe,e,0.,0.,2) for e in energies)
    def total_function(par,order=64):return jnp.stack([com_total(par,r[1],order=order,**opts(r[0])) for r in totals_rows])
    totals_fn=jax.jit(total_function);totals=np.asarray(totals_fn(p))
    np.testing.assert_allclose(bins_native[1::2],totals[[i for i,r in enumerate(totals_rows) if r[1] in (5.,20.)]],rtol=3e-10,atol=1e-24)
    ref_tight=np.array([r['value'] for r in native(totals_rows,tolerance=1e-10)[1:]])
    ref_loose=np.array([r['value'] for r in native(totals_rows,tolerance=1e-8)[1:]])
    unsplit_rows=[(*r[:-1],1) for r in totals_rows]
    ref_default=np.array([r['value'] for r in native(unsplit_rows,tolerance=0)[1:]])
    ref_unsplit_tight=np.array([r['value'] for r in native(unsplit_rows,tolerance=1e-10)[1:]])
    relative=lambda a,b:float(np.max(abs(a-b)/np.maximum(abs(b),1e-18)))
    base={'identity_hash':identity_hash,'profile':'G21_11a_00_000/LwlynSmithQELCCPXSec/Dipole/BBA07/NativeFullCOM','parameters':p,'metadata':meta,'point_count':len(rows),'max_relative_point_error':relative(values,reference),'native_total_relative_error':relative(totals,ref_tight),'native_total_refinement':relative(ref_loose,ref_tight),'default_native_total_relative_error':relative(totals,ref_default),'standalone_total_refinement':relative(np.asarray(total_function(p,32)),totals),'total_rows':totals_rows,'totals':totals.tolist(),'native_totals':ref_tight.tolist(),'native_totals_default':ref_default.tolist(),'native_totals_unsplit_tight':ref_unsplit_tight.tolist(),'reference_total_profile':'native FullQELdXSec with native support-split COM bounds, abs tolerance1e-26, max500000; distinct from unpartitioned NewQELXSec::Integral','xml_derivatives':[],'complete':False}
    atomic(out/'summary.json',base)
    atomic(out/'fixtures.json',{'parameters':p,'metadata':meta,'rows':data[1:],'totals':native(totals_rows,tolerance=1e-10)[1:]})
    print(f'COM nominal: points {base["max_relative_point_error"]:.3g}; native totals {base["native_total_relative_error"]:.3g}; native refinement {base["native_total_refinement"]:.3g}; JAX refinement {base["standalone_total_refinement"]:.3g}',flush=True)
    np.testing.assert_allclose(totals,ref_tight,rtol=2e-8,atol=1e-23)
    assert base['native_total_refinement']<2e-8
    assert base['standalone_total_refinement']<2e-6
    if not args.pilot:
        jac=jax.jacfwd(fn)(p);total_jac=jax.jacfwd(totals_fn)(p)
        coarse_total_jac=jax.jacfwd(jax.jit(lambda par:total_function(par,32)))(p)
        for key in keys:
            scale=max(abs(p[key]),1.);ad=np.asarray(jac[key]);den=np.maximum(abs(reference),1e-18)
            sensitivity=np.max(abs(ad)/np.maximum(abs(reference),1e-14));fdscale=min(scale,1/max(sensitivity,1e-30));errors=[];total_errors=[]
            for relstep in (1e-5,3e-6):
                h=fdscale*relstep;pair=[];total_pair=[]
                for sign in (-1,1):
                    ov={key:p[key]+sign*h};changed=dict(p,**ov)
                    rr=np.array([r['value'] for r in native(rows,ov)[1:]]);pair.append(rr)
                    np.testing.assert_allclose(fn(changed),rr,rtol=2e-10,atol=1e-24)
                    tr=np.array([r['value'] for r in native(totals_rows,ov,tolerance=1e-10)[1:]]);total_pair.append(tr)
                    np.testing.assert_allclose(totals_fn(changed),tr,rtol=2e-8,atol=1e-23)
                err=float(np.max(abs(((pair[1]-pair[0])/(2*h)-ad)*scale)/den));errors.append(err)
                terr=float(np.max(abs(((total_pair[1]-total_pair[0])/(2*h)-np.asarray(total_jac[key]))*scale)/np.maximum(abs(ref_tight),1e-18)));total_errors.append(terr)
                assert err<3e-5,(key,'point FD',err)
                assert terr<3e-5,(key,'native total FD',terr)
            refinement=float(np.max(abs((np.asarray(coarse_total_jac[key])-np.asarray(total_jac[key]))*scale)/np.maximum(abs(totals),1e-18)))
            assert refinement<2e-5,(key,'total derivative quadrature refinement',refinement)
            base['xml_derivatives'].append({'key':key,'total_derivative_refinement':refinement,'relative_steps':[1e-5,3e-6],'absolute_steps':[fdscale*1e-5,fdscale*3e-6],'point_scaled_errors':errors,'native_total_scaled_errors':total_errors})
            atomic(out/'summary.json',base)
            print(f'COM XML {len(base["xml_derivatives"])}/{len(keys)} {key}: point {max(errors):.3g}, native total {max(total_errors):.3g}',flush=True)
    unclipped=np.array([com_total(p,r[1],order=512,coordinate='linear_cosine',**dict(opts(r[0]),q2_min=0.)) for r in totals_rows])
    base['native_unsplit_vs_zero_Q2_floor_relative_error']=relative(ref_unsplit_tight,unclipped)
    base['standalone_totals_without_Q2_floor']=unclipped.tolist()
    old=np.array([q2_integral('LlewellynSmithCC',p,r[1],order=128,**opts(r[0])) for r in totals_rows])
    base.update(complete=True,qualification='sampled_nominal_only' if args.pilot else 'sampled_native_COM_values_totals_and_all_XML_derivatives',old_density_total_relative_difference=((old-totals)/np.maximum(abs(totals),1e-30)).tolist(),elapsed_seconds=time.monotonic()-started,fresh_native_calls=calls,fresh_native_seconds=native_seconds,standalone_source_hashes={str(p):sha(p) for p in (ROOT/'src/genie_diff_scanner/models/free_weak_com.py',ROOT/'src/genie_diff_scanner/models/free_weak.py',ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',Path(__file__))})
    atomic(out/'summary.json',base)
    lock.seek(0);lock.truncate();lock.write(json.dumps({'owner':None,'state':'released','previous_owner':'p10_form_factors'}));lock.flush();lock.close()
    print(f'COM validation finished {calls} fresh vectors in {base["elapsed_seconds"]:.1f}s',flush=True)
if __name__=='__main__':main()
