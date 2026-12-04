#!/usr/bin/env python3
"""Checkpointed direct-native radial measure and moving-shell XML derivatives."""
import argparse, fcntl, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_general as n,nuclear_radial as r
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1]
GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args()
    if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset ambient native overrides')
    binary=ROOT/'out/reference/nuclear_radial'
    native_paths=list((GENIE/'config').rglob('*.xml'))+list((GENIE/'lib').glob('*.dylib'))+list((GENIE/'src/Physics/NuclearState').glob('*.*'))
    native_paths += [GENIE/'src/Physics/Common/VertexGenerator.cxx',GENIE/'src/Physics/Common/VertexGenerator.h',GENIE/'data/evgen/catalogues/pdg/genie_pdg_table.txt']
    native_identity={'genie_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=GENIE,text=True).strip(),'native_hashes':{str(p):sha(p) for p in native_paths if p.is_file()},'binary_sha256':sha(binary),'build':json.loads((ROOT/'out/reference/nuclear-radial-build-command.json').read_text()),'tune':'G21_11a_00_000','override_environment':'GXMLPATH explicitly unset before BuildTune'}
    if native_identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Wrong native source commit')
    sources=['src/genie_diff_scanner/models/nuclear_general.py','src/genie_diff_scanner/models/nuclear_radial.py','reference/nuclear_radial.cxx','scripts/build_nuclear_radial_reference.py','scripts/validate_nuclear_radial.py','src/genie_diff_scanner/numerics/moving_boundary.py','uv.lock']
    identity={'native':native_identity,'sources':{p:sha(ROOT/p) for p in sources},'jax':jax.__version__,'x64':True,'gates':{'moment_relative':2e-9,'moment_absolute':2e-12,'fd_scaled':3e-6},'units':dict(zip(r.STATISTICS,['1','GeV','GeV^2','fm^2','GeV','GeV^3','fm^2 GeV^2'])),'scope':'LocalFGM ordinary volume vertices; deterministic removal; MB disabled; no cross-section fold'}
    out=args.output.resolve();seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
    if out.exists():
        if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or identity-matching resume')
    else:out.mkdir(parents=True);write(out/'identity.json',identity)
    if seed and json.loads((seed/'identity.json').read_text())['native']!=native_identity:ap.error('Native reuse identity mismatch')
    if seed:
        runtime=seed/'runtime-images.json'
        if not runtime.exists():ap.error('Native reuse requires a completed runtime-image identity')
        if any(sha(p)!=digest for p,digest in json.loads(runtime.read_text())['hashes'].items()):
            ap.error('Previously loaded native runtime image changed')
    completed=[];fresh=0;started=time.monotonic();images={}
    def native(label,case,order=16):
        nonlocal fresh
        data=out/(label+'.json');receipt=out/(label+'.receipt.json');log=out/(label+'.log')
        inputs=dict(case,order=order)
        if seed and not receipt.exists() and (seed/receipt.name).exists():
            prior=json.loads((seed/receipt.name).read_text())
            if prior['inputs']!=inputs or prior['sha256']!=sha(seed/data.name):raise RuntimeError('Reuse mismatch '+label)
            shutil.copyfile(seed/data.name,data);shutil.copyfile(seed/log.name,log);write(receipt,dict(prior,reused_from=str(seed)))
        if receipt.exists():
            prior=json.loads(receipt.read_text())
            if prior['inputs']!=inputs or prior['sha256']!=sha(data):raise RuntimeError('Checkpoint mismatch '+label)
            if 'image_hashes' not in prior and not seed:raise RuntimeError('Checkpoint lacks runtime image identity '+label)
            if any(sha(p)!=digest for p,digest in prior.get('image_hashes',{}).items()):raise RuntimeError('Checkpoint runtime changed '+label)
        else:
            if data.exists():raise RuntimeError('Unreceipted output preserved '+str(data))
            fields=('a','z','neutron','pmax','cutoff','src_fraction','removal','r0','method','momentum_dependent','force_positive')
            cmd=[str(binary)]+[str(int(case[k])) if isinstance(case[k],bool) else str(case[k]) for k in fields]+[str(order),str(data)]
            t=time.monotonic()
            with log.open('w') as stream:subprocess.run(cmd,env=dict(os.environ,GENIE=str(GENIE)),stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=60)
            write(receipt,{'inputs':inputs,'command':cmd,'sha256':sha(data),'seconds':time.monotonic()-t});fresh+=1
        result=json.loads(data.read_text())
        for path in result['loaded_images']:
            p=Path(path)
            if p.is_file():
                if path not in images:images[path]=sha(p)
                elif images[path]!=sha(p):raise RuntimeError('Loaded image changed '+path)
        receipt_data=json.loads(receipt.read_text())
        receipt_data['image_hashes']={p:images[p] for p in result['loaded_images'] if p in images}
        write(receipt,receipt_data)
        if max(abs(row[2]-row[3]) for row in result['public_prob_checks'])!=0:raise AssertionError('Private/public native accessor mismatch')
        print(f'native {label}: {result["histograms"]} histograms; invalid radial probability={result["invalid_radial_probability"]:.3g}',flush=True)
        return result
    def parameters(c):return n.LocalParameters(*(c[k] for k in ('pmax','cutoff','src_fraction'))),r.RadialParameters(c['r0'],c['removal'])
    def setup(c,native_result):
        target=n.Target(c['a'],c['z'],c['neutron']);spec=r.RadialSpec(n.HistogramSpec.at(c['pmax']),'density' if c['method'] else 'uniform_volume',c['momentum_dependent'],c['force_positive'])
        def evaluate(v,order):return r.joint_statistics(n.LocalParameters(*v[:3]),r.RadialParameters(*v[3:]),target,native_result['mass'],spec,gauss_legendre(order),hbarc=native_result['hbarc'])
        return target,spec,evaluate
    base=dict(a=12,z=6,neutron=False,pmax=1.0005,cutoff=.70037,src_fraction=.2,removal=.0317,r0=1.4,method=1,momentum_dependent=True,force_positive=True)
    cases=[]
    for a,z in [(4,2),(12,6),(16,8),(40,18),(56,26),(208,82)]:
        for neutron in (False,True):cases.append((f'target-{a}-{int(neutron)}',dict(base,a=a,z=z,neutron=neutron)))
    for label,changes in [('constant',dict(momentum_dependent=False,force_positive=False)),('signed-removal',dict(force_positive=False)),('uniform-volume',dict(method=0)),('finite-density-radius',dict(r0=.55)),('uncorrelated-empty-tail',dict(src_fraction=0.)),('uncorrelated-uniform',dict(src_fraction=0.,method=0)),('core-only-rounding',dict(pmax=.1005,cutoff=.09,method=0)),('zero-offset-positive',dict(removal=0.,method=0))]:cases.append((label,dict(base,**changes)))
    with (ROOT/'out/full-port-heavy.lock').open('w') as lock:
        print('Waiting for shared heavy-work lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
        for label,c in cases:
            oracle=native(label,c);target,spec,evaluate=setup(c,oracle);p,rp=parameters(c);v=jnp.array((*p,*rp))
            low=jax.jit(lambda x:evaluate(x,8))(v);high=jax.jit(lambda x:evaluate(x,16))(v);jax.block_until_ready(high)
            values=np.asarray(high.partial_values);reference=np.asarray(oracle['values'])
            tolerance=2e-12+2e-9*np.abs(reference)
            error=np.abs(values-reference);refine=np.abs(values-np.asarray(low.partial_values))
            if np.any(error>tolerance) or np.any(refine>tolerance):raise AssertionError((label,'value/refinement',error.tolist(),refine.tolist()))
            missing=float(high.invalid_radial_probability)
            if abs(missing-oracle['invalid_radial_probability'])>2e-12:raise AssertionError('Invalid radial probability mismatch')
            if (missing>0)==bool(high.valid):raise AssertionError('Missing measure status mismatch')
            if abs(float(high.mean_precondition_acceptance)-oracle['mean_precondition_acceptance'])>2e-10:raise AssertionError('Conditioning normalization mismatch')
            if not np.all(np.isnan(np.asarray(high.errors))):raise AssertionError('Raw fixed rule error must be unknown')
            completed.append({'case':label,'max_abs_error':float(error.max()),'max_relative_error':float(np.max(error/np.maximum(np.abs(reference),1e-12))),'max_refinement_difference':float(refine.max()),'valid':bool(high.valid),'invalid_radial_probability':missing,'mean_precondition_acceptance':float(high.mean_precondition_acceptance)})
            write(out/'progress.json',{'completed':completed,'elapsed_seconds':time.monotonic()-started});jax.clear_caches()
        derivatives=[]
        # Finite density radius has an appreciable moving R0 endpoint; uniform
        # volume independently covers the other native vertex branch.
        for label,c in [('density-fd',dict(base,r0=.55)),('uniform-fd',dict(base,method=0))]:
            oracle=native(label,c,24);target,spec,evaluate=setup(c,oracle);p,rp=parameters(c);v=jnp.array((*p,*rp))
            names=('pmax','cutoff','src_fraction','r0','removal')
            r.derivative_domain(p,rp,target,oracle['mass'],spec,names,hbarc=oracle['hbarc'])
            fun=jax.jit(lambda x:evaluate(x,16).values);ad=np.asarray(jax.jit(jax.jacfwd(fun))(v));reverse=np.asarray(jax.jit(jax.jacrev(fun))(v))
            if not np.all(np.isfinite(ad)) or np.max(np.abs(ad-reverse))>2e-9:raise AssertionError('Forward/reverse AD mismatch')
            for column,name in enumerate(names):
                for step in (1e-5,3e-6):
                    pair=[]
                    for sign in (-1,1):
                        changed=dict(c);changed[name]+=sign*step
                        pair.append(np.asarray(native(f'{label}-{name}-{step}-{sign}',changed,24)['values']))
                    fd=(pair[1]-pair[0])/(2*step)
                    scaled=float(np.max(np.abs(fd-ad[:,column])/(1+np.abs(ad[:,column]))))
                    if scaled>3e-6:raise AssertionError((label,name,step,scaled,fd,ad[:,column]))
                    derivatives.append({'profile':label,'parameter':name,'step':step,'max_scaled_error':scaled})
                    write(out/'derivative-progress.json',derivatives)
            jax.clear_caches()
        # Independent native order doubling, separate from JAX refinement.
        for label,c in [('native-refine-c12',base),('native-refine-pb',dict(base,a=208,z=82,neutron=True))]:
            low=native(label+'-16',c,16);high=native(label+'-32',c,32)
            difference=np.abs(np.array(high['values'])-low['values'])
            if np.any(difference>2e-12+2e-9*np.abs(high['values'])):raise AssertionError('Native refinement failed')
            completed.append({'case':label,'native_refinement_abs':float(difference.max())})
    write(out/'runtime-images.json',{'hashes':images,'unreadable_system_images':sorted(set(oracle['loaded_images'])-set(images))})
    summary={'passed':True,'native_cases':len(list(out.glob('*.receipt.json'))),'fresh_native_processes':fresh,'checks':completed,'derivatives':derivatives,'max_fd_scaled_error':max(d['max_scaled_error'] for d in derivatives),'seconds':time.monotonic()-started,'qualification':'joint LocalFGM radial/momentum/deterministic-removal measure for recorded targets and ordinary volume vertices; per-radius positive-removal normalization; five active XML controls; two-step native FD; pure JAX','not_qualified':['MB replacement','empty native histogram region','final-fill-carrying pmax derivatives','nuclear cross-section fold','full tune closure','SF/1d/EffectiveSF/map']}
    write(out/'summary.json',summary);print(json.dumps({k:summary[k] for k in ('passed','native_cases','fresh_native_processes','max_fd_scaled_error','seconds')}),flush=True)
if __name__=='__main__':main()
