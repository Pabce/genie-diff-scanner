#!/usr/bin/env python3
"""Checkpointed, process-isolated native comparison of elastic/axial kernels.

Every configuration gets a new native process. Atomic cache entries are accepted
only with identical source/runtime/input hashes and verified output hashes.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models.elastic_form_factors import elastic_parameter_keys,axial_parameter_keys,elastic_form_factors,axial_form_factor
from genie_diff_scanner.models.free_elastic import rosenbluth_dq2,rosenbluth_bin,native_em_q2_limits

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))
ALGORITHMS={('elastic',m):m+('ELFormFactorModel' if m=='ZExp' else 'ELFormFactorsModel') for m in ('Dipole','Galster','BBA03','BBA05','BBA07','ZExp')}
ALGORITHMS.update({('axial',m):m+'AxialFormFactorModel' for m in ('Dipole','MArun','ZExp')})


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');tmp.replace(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--models',nargs='*');ap.add_argument('--nominal-only',action='store_true');ap.add_argument('--rosenbluth-only',action='store_true');args=ap.parse_args()
    if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset ambient XML/PDG overrides')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);cache=out/'cache';cache.mkdir(exist_ok=True)
    previous=out/'summary.json'
    if previous.exists():
        histories=out/'runs';histories.mkdir(exist_ok=True)
        (histories/f'before-{time.time_ns()}.json').write_bytes(previous.read_bytes())
    exe=ROOT/'out/reference/elastic_form_factors'
    src=GENIE/'src/Physics/QuasiElastic/XSection'
    paths=[exe,ROOT/'reference/elastic_form_factors.cxx',ROOT/'reference/export_genie_runtime.cxx',GENIE/'src/Framework/Conventions/Constants.h',GENIE/'data/evgen/catalogues/pdg/genie_pdg_table.txt']
    paths+=list(src.glob('*FormFactor*.cxx'))+[src/'RosenbluthPXSec.cxx']
    paths+=list((GENIE/'config').glob('*FormFactor*.xml'))+[GENIE/'config/CommonParam.xml',GENIE/'config/G21_11a/CommonParam.xml',GENIE/'config/RosenbluthPXSec.xml']
    paths+=list((GENIE/'lib').glob('*.dylib'))
    pilot=ROOT/'audit/full-port-execution-2026-10-31/elastic/pilot/dipole.jsonl'
    if pilot.exists():
        images=json.loads(pilot.read_text().splitlines()[0])['loaded_images']
        paths += [Path(x) for x in images if Path(x).is_file()]
    paths += [GENIE/'src/Framework/Utils/KineUtils.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Numerical/MathUtils.cxx']
    identity={'genie_commit':subprocess.check_output(['git','-C',str(GENIE),'rev-parse','HEAD'],text=True).strip(),'files':{str(p):sha(p) for p in paths if p.is_file()},'genie':str(GENIE),'format':1}
    if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':raise RuntimeError('Reference commit changed')
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    atomic(out/'identity.json',identity)
    atomic(out/f'identity-{identity_hash}.json',identity)
    start=time.monotonic();calls=0;native_seconds=0.
    points=[(target,hit,probe,e,q,0) for target,hit,probe,e in ((1000010010,2212,11,3.),(1000000010,2112,-11,3.),(1000060120,2112,11,1.2)) for q in (0.,1e-5,.02,.12,.7,1.5,6.1,10.)]
    def native(algorithm,rows,overrides=None):
        nonlocal calls,native_seconds
        request=json.loads(json.dumps({'identity':identity_hash,'algorithm':algorithm,'rows':rows,'overrides':overrides or {}}))
        key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest();meta=cache/(key+'.json');data=cache/(key+'.json.gz')
        if meta.exists() and data.exists():
            receipt=json.loads(meta.read_text())
            if receipt['request']!=request or receipt['output_sha256']!=sha(data):raise RuntimeError('Invalid saved native state')
            parsed=json.loads(gzip.decompress(data.read_bytes()));return parsed
        inp=cache/(key+'.txt');raw=cache/(key+'.partial.jsonl');log=cache/(key+'.log')
        inp.write_text(''.join(' '.join(map(str,row))+'\n' for row in rows))
        if raw.exists():raw.rename(cache/(key+f'.incomplete-{time.time_ns()}.jsonl'))
        command=[str(exe),'genie::'+algorithm,'Default',str(inp),str(raw)]+[f'{k}={v}' for k,v in sorted((overrides or {}).items())]
        t=time.monotonic()
        with log.open('w') as f:subprocess.run(command,env=dict(os.environ,GENIE=str(GENIE)),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
        elapsed=time.monotonic()-t;native_seconds+=elapsed
        parsed=[json.loads(x) for x in raw.read_text().splitlines()]
        if len(parsed)!=len(rows)+1:raise RuntimeError('Incomplete native output')
        if not all(np.all(np.isfinite(x['value'])) for x in parsed[1:]):raise RuntimeError('Nonfinite native value')
        tmp=data.with_suffix('.tmp');tmp.write_bytes(gzip.compress(json.dumps(parsed).encode(),mtime=0));tmp.replace(data)
        atomic(meta,{'request':request,'output_sha256':sha(data),'elapsed_seconds':elapsed,'command':command})
        raw.unlink();inp.unlink();log.unlink();calls+=1
        if calls%10==0:print(f'Native elastic progress: {calls} new configs, {time.monotonic()-start:.1f}s',flush=True)
        return parsed
    summaries=[]
    for (family,model),alg in ALGORITHMS.items():
        label=family+'-'+model
        if args.rosenbluth_only:continue
        if args.models and label not in args.models:continue
        print(f'Validating {label}',flush=True)
        base_overrides={'QEL-Gep0':1.,'QEL-Gmp0':2.793,'QEL-Gen0':0.,'QEL-Gmn0':-1.913042} if (family,model)==('elastic','ZExp') else {}
        base=native(alg,points,base_overrides);meta=base[0];reg=meta['registry']
        kmax=int(reg.get('QEL-Kmax',{'value':4})['value']);q4=bool(reg.get('QEL-Q4limit',{'value':True})['value'])
        keys=elastic_parameter_keys(model,kmax) if family=='elastic' else axial_parameter_keys(model,kmax)
        p={k:float(reg[k]['value']) for k in keys}
        q=jnp.array([x[4] for x in points]);mass=jnp.array([meta['proton_mass'] if x[1]==2212 else meta['neutron_mass'] for x in points])
        def evaluate(par):
            if family=='elastic':return elastic_form_factors(model,par,q,mass,kmax=kmax,q4_limit=q4)
            return jnp.stack([axial_form_factor(model,par,row[4],energy=row[3],target_a=12 if row[0]==1000060120 else 1,kmax=kmax,q4_limit=q4) for row in points])[:,None]
        fn=jax.jit(evaluate);pred=np.asarray(fn(p));ref=np.asarray([r['value'] for r in base[1:]])
        maxerr=float(np.max(np.abs(pred-ref)));np.testing.assert_allclose(pred,ref,rtol=5e-10,atol=3e-11,err_msg=label)
        derivatives=[]
        if not args.nominal_only:
            jac=jax.jacfwd(fn)(p)
            for key in keys:
                scale=max(abs(p[key]),1.)
                errors=[];steps=[]
                sensitivity=float(np.max(np.abs(np.asarray(jac[key]))/(np.abs(pred)+1e-3)))
                fd_scale=min(scale,1/max(sensitivity,1e-30))
                for step in (1e-5,3e-6):
                    h=fd_scale*step;steps.append(h)
                    pair=[]
                    for sign in (-1,1):
                        changed=native(alg,points,dict(base_overrides,**{key:p[key]+sign*h}))
                        native_value=np.asarray([r['value'] for r in changed[1:]])
                        standalone_value=np.asarray(fn(dict(p,**{key:p[key]+sign*h})))
                        np.testing.assert_allclose(standalone_value,native_value,rtol=5e-10,atol=3e-11,err_msg=label+':'+key+' perturbed value')
                        pair.append(native_value)
                    fd=(pair[1]-pair[0])/(2*h);ad=np.asarray(jac[key]);err=float(np.max(abs((ad-fd)*scale)))
                    np.testing.assert_allclose(ad*scale,fd*scale,rtol=1e-4,atol=2e-6,err_msg=label+':'+key)
                    errors.append(err)
                derivatives.append({'key':key,'relative_steps':[1e-5,3e-6],'absolute_steps':steps,'max_scaled_absolute_errors':errors})
        # Discrete alternatives have independent native receipts.
        alternatives=[]
        if model=='ZExp':
            changed=native(alg,points,dict(base_overrides,**{'QEL-Q4limit':'false'}));ref2=np.asarray([r['value'] for r in changed[1:]])
            if family=='elastic':val2=np.asarray(elastic_form_factors(model,p,q,mass,kmax=kmax,q4_limit=False))
            else:val2=np.asarray(axial_form_factor(model,p,q,kmax=kmax,q4_limit=False))[:,None]
            np.testing.assert_allclose(val2,ref2,rtol=1e-11,atol=1e-11);alternatives.append('QEL-Q4limit=false values only')
        if model=='Galster':
            changed=native(alg,points,{'isIsoscalarNucleon':'true'});ref2=np.asarray([r['value'] for r in changed[1:]])
            val2=np.asarray(elastic_form_factors(model,p,q,mass,isoscalar=True,proton_mass=meta['proton_mass'],neutron_mass=meta['neutron_mass']))
            np.testing.assert_allclose(val2,ref2,rtol=1e-11,atol=1e-11);alternatives.append('isIsoscalarNucleon=true values only')
        summaries.append({'family':family,'model':model,'fixture_overrides':base_overrides,'native_default_blocker':'Missing QEL-Gep0/Gmp0/Gen0/Gmn0 in native XML; explicit direct-model fixture used' if base_overrides else None,'parameters':p,'points':len(points),'max_abs_value_error':maxerr,'derivatives':derivatives,'alternatives':alternatives,'qualification':'sampled_values_and_xml_fd' if derivatives else 'sampled_values_only','q2_sample_GeV2':[0.,1e-5,.02,.12,.7,1.5,6.1,10.]})
        atomic(out/'summary.json',{'identity_hash':identity_hash,'standalone_source_hashes':{str(path):sha(path) for path in (ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',ROOT/'src/genie_diff_scanner/models/free_elastic.py',Path(__file__))},'jax_version':jax.__version__,'numpy_version':np.__version__,'models':summaries,'elapsed_seconds':time.monotonic()-start,'new_native_seconds':native_seconds,'new_native_configs':calls,'complete':False})
    if args.rosenbluth_only:
        rp=[]
        for hit,mass in ((2212,.938272081),(2112,.939565413)):
            for probe in (11,-11):
                for e in (.3,1.,3.):
                    qmax=4*e*e/(1+2*e/mass)
                    for frac in (.01,.2,.8):rp.append((1000010010 if hit==2212 else 1000000010,hit,probe,e,.02+frac*(qmax-.02),0))
        for hit,mass in ((2212,.938272081),(2112,.939565413)):
            _,qhi=native_em_q2_limits(1.,mass)
            for q in (0.,.02-1e-8,.02,.02+1e-8,float(qhi)*(1-1e-8),float(qhi)*(1+1e-8),4/(1+2/mass)):
                rp.append((1000010010 if hit==2212 else 1000000010,hit,11,1.,q,0))
        base=native('RosenbluthPXSec',rp);meta=base[0]
        keys=elastic_parameter_keys('BBA07');p={k:float(meta['ff_registry'][k]['value']) for k in keys};p['QEL-EM-XSecScale']=float(meta['registry']['QEL-EM-XSecScale']['value'])
        energy=jnp.array([r[3] for r in rp]);qvals=jnp.array([r[4] for r in rp]);is_proton=jnp.array([r[1]==2212 for r in rp])
        masses=jnp.where(is_proton,meta['proton_mass'],meta['neutron_mass'])
        def evaluate(par):
            ff=elastic_form_factors('BBA07',par,qvals,masses)
            vp=rosenbluth_dq2(energy,qvals,masses,ff,proton=True,alpha=meta['alpha'],scale=par['QEL-EM-XSecScale'])
            vn=rosenbluth_dq2(energy,qvals,masses,ff,proton=False,alpha=meta['alpha'],scale=par['QEL-EM-XSecScale'])
            return jnp.where(is_proton,vp,vn)
        fn=jax.jit(evaluate);pred=np.asarray(fn(p));ref=np.asarray([r['value'][0] for r in base[1:]])
        np.testing.assert_allclose(pred,ref,rtol=2e-12,atol=1e-16)
        derivatives=[];jac=jax.jacfwd(fn)(p)
        for key in p:
            scale=max(abs(p[key]),1.);errors=[]
            for step in (1e-5,3e-6):
                h=scale*step;pair=[]
                for sign in (-1,1):
                    native_value=np.asarray([r['value'][0] for r in native('RosenbluthPXSec',rp,{key:p[key]+sign*h})[1:]])
                    np.testing.assert_allclose(np.asarray(fn(dict(p,**{key:p[key]+sign*h}))),native_value,rtol=2e-12,atol=1e-16,err_msg=key+' perturbed value')
                    pair.append(native_value)
                fd=(pair[1]-pair[0])/(2*h);ad=np.asarray(jac[key]);den=np.maximum(abs(ref),1e-12)
                err=float(np.max(abs((fd-ad)*scale)/den));assert err<2e-6,(key,err)
                errors.append(err)
            derivatives.append({'key':key,'relative_steps':[1e-5,3e-6],'max_derivative_error_over_nominal':errors})
        # Integrate native point values over analytically derived moving Q² bounds.
        bins=[]
        for hit,mass in ((2212,meta['proton_mass']),(2112,meta['neutron_mass'])):
            for order in (32,64):
                e=2.;lo=.9;hi=1.5;x,w=np.polynomial.legendre.leggauss(order)
                qa=2*mass*(e-hi);qb=2*mass*(e-lo);qnodes=(qa+qb)/2+(qb-qa)/2*x
                rows=[(1000010010 if hit==2212 else 1000000010,hit,11,e,float(q),0) for q in qnodes]
                values=native('RosenbluthPXSec',rows)
                oracle=np.dot(w,[r['value'][0] for r in values[1:]])*(qb-qa)/2
                v=float(rosenbluth_bin('BBA07',p,e,lo,hi,-1.,1.,mass,proton=hit==2212,alpha=meta['alpha'],order=order))
                np.testing.assert_allclose(v,oracle,rtol=2e-12,atol=1e-16)
                bins.append({'hit':hit,'order':order,'native_integral_GeV_minus2':oracle,'standalone':v})
        summaries.append({'family':'free-QE-EM','model':'Rosenbluth-BBA07','parameters':p,'points':len(rp),'max_abs_value_error':float(np.max(abs(pred-ref))),'derivatives':derivatives,'bins':bins,'qualification':'sampled_free_target_values_xml_fd_and_bin_integrals','domain':{'energy_GeV':[.3,1.,3.],'probe':[11,-11],'hit':[2212,2112],'q2':'three interior fractions of [0.02, massless Q2max]; exact endpoints unqualified'}})
    atomic(out/'summary.json',{'identity_hash':identity_hash,'standalone_source_hashes':{str(path):sha(path) for path in (ROOT/'src/genie_diff_scanner/models/elastic_form_factors.py',ROOT/'src/genie_diff_scanner/models/free_elastic.py',Path(__file__))},'jax_version':jax.__version__,'numpy_version':np.__version__,'models':summaries,'elapsed_seconds':time.monotonic()-start,'new_native_seconds':native_seconds,'new_native_configs':calls,'complete':True})
    print(f'Finished {len(summaries)} form-factor cases in {time.monotonic()-start:.1f}s',flush=True)

if __name__=='__main__':main()
