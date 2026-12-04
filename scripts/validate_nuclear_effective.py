#!/usr/bin/env python3
"""Native EffectiveSF histogram/maps/channel validation with atomic resume."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_general as n,nuclear_effective as e
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 binary=ROOT/'out/reference/nuclear_effective';build=json.loads((ROOT/'out/reference/nuclear-effective-build.json').read_text())
 if build['source_sha256']!=sha(ROOT/'reference/nuclear_effective.cxx') or build['binary_sha256']!=sha(binary):ap.error('Rebuild stale native binary')
 previous_runtime=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-radial/qualification-v3/runtime-images.json').read_text())['hashes']
 paths=list((GENIE/'config').rglob('*.xml'))+list((GENIE/'src/Physics/NuclearState').glob('*.*'))+[GENIE/'src/Framework/Utils/ConfigIsotopeMapUtils.cxx',GENIE/'data/evgen/catalogues/pdg/genie_pdg_table.txt']+[Path(p) for p in previous_runtime if Path(p).is_file()]
 native_id=dict(build=build,files={str(p):sha(p) for p in paths},tune='G21_11a_00_000',commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=GENIE,text=True).strip())
 if native_id['commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Wrong GENIE commit')
 sources=['src/genie_diff_scanner/models/nuclear_effective.py','src/genie_diff_scanner/models/nuclear_general.py','reference/nuclear_effective.cxx','reference/catalogue_json.h','scripts/validate_nuclear_effective.py','scripts/build_nuclear_effective_reference.py']
 identity=dict(native=native_id,sources={p:sha(ROOT/p) for p in sources},jax=jax.__version__,x64=True,gates=dict(bin_absolute=2e-13,scalar_absolute=1e-13,fd_scaled=3e-6))
 out=args.output.resolve();seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or matching resume')
 else:out.mkdir(parents=True);write(out/'identity.json',identity)
 if seed and json.loads((seed/'identity.json').read_text())['native']!=native_id:ap.error('Native reuse identity mismatch')
 records=[];fresh=0;start=time.monotonic()
 def native(label,a=12,z=6,neutron=False,overrides=None):
  nonlocal fresh
  overrides=overrides or {};request=dict(a=a,z=z,neutron=neutron,overrides=overrides)
  data=out/(label+'.json');receipt=out/(label+'.receipt.json');log=out/(label+'.log')
  if seed and not receipt.exists() and (seed/receipt.name).exists():
   old=json.loads((seed/receipt.name).read_text())
   if old['request']!=request or old['sha256']!=sha(seed/data.name):raise RuntimeError('Reuse mismatch')
   for p in (data,log):shutil.copyfile(seed/p.name,p)
   write(receipt,dict(old,reused_from=str(seed)))
  if receipt.exists():
   old=json.loads(receipt.read_text())
   if old['request']!=request or old['sha256']!=sha(data) or any(sha(p)!=h for p,h in old['images'].items()):raise RuntimeError('Checkpoint mismatch')
  else:
   if data.exists():raise RuntimeError('Unreceipted output preserved')
   cmd=[str(binary),str(a),str(z),str(int(neutron)),str(data)]+[k+'='+('true' if v is True else 'false' if v is False else repr(v)) for k,v in overrides.items()]
   began=time.monotonic()
   with log.open('w') as f:subprocess.run(cmd,env=dict(os.environ,GENIE=str(GENIE)),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
   raw=json.loads(data.read_text());images={p:sha(p) for p in raw['loaded_images'] if Path(p).is_file()}
   write(receipt,dict(request=request,command=cmd,sha256=sha(data),seconds=time.monotonic()-began,images=images));fresh+=1
  raw=json.loads(data.read_text());reg={k:v['value'] for k,v in raw['registry'].items()};target=n.Target(a,z,neutron);p,keys=e.resolve(reg,target);spec=e.Spec(n.HistogramSpec.at(p.pmax),reg['UseElFFTransverseEnhancement'],reg['EjectSecondNucleon2p2h'])
  h=e.histogram(p,spec);diff=float(np.max(np.abs(np.asarray(h.masses)-raw['probabilities'])))
  if abs(sum(raw['probabilities'])-1)>1e-12:raise AssertionError('Native histogram normalization')
  weights=np.array([min(1.,raw['fraction']/raw['modifier']),max(0.,1-raw['fraction']/raw['modifier'])])
  if not bool(h.valid) or diff>2e-13:raise AssertionError((label,'bin mismatch',diff))
  if abs(float(e.binding_energy(p))-raw['binding'])>1e-13 or np.max(np.abs(e.channel_weights(p,spec)-weights))>1e-13:raise AssertionError((label,'channel mismatch'))
  if max(abs(s[1]-raw['binding']) for s in raw['samples'])>1e-13:raise AssertionError('Native sampled removal mismatch')
  records.append(dict(label=label,bin_error=diff,keys=keys,channel_weights=weights.tolist(),sample_types=sorted(set(s[2] for s in raw['samples']))));print(f'EffectiveSF {label}: max bin error {diff:.3g}',flush=True)
  return raw,p,spec,keys
 baseline={'MomentumMax':1.0005,'MomentumCutOff':.65037,'UseElFFTransverseEnhancement':True}
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for shared heavy-work lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  for a,z in [(2,1),(3,1),(4,2),(12,6),(20,10),(28,14),(40,18),(56,26),(208,82)]:
   for neutron in (False,True):native(f'range-{a}-{int(neutron)}',a,z,neutron,baseline)
  for label,changes in [('no-te',{'UseElFFTransverseEnhancement':False}),('no-eject',{'EjectSecondNucleon2p2h':False}),('rounded-endpoint',{'MomentumMax':.1005,'MomentumCutOff':.1005}),('scalar-fallback',{'BindingEnergy@LowA=8;HighA=16':-.01,'f1p1h@LowA=8;HighA=16':-.1,'TransEnhf1p1hMod@LowA=12;HighA=419':0.}),('saturated-channel',{'TransEnhf1p1hMod@LowA=12;HighA=419':.5}),('exact-isotope',{'bs@Pdg=1000060120':2.,'bp@Pdg=1000060120':.7,'alpha@Pdg=1000060120':12.,'beta@Pdg=1000060120':10.,'c1@Pdg=1000060120':195.,'c2@Pdg=1000060120':9.,'c3@Pdg=1000060120':.00005,'BindingEnergy@Pdg=1000060120':.03}),('incomplete-isotope',{'bs@Pdg=1000060120':2.}),('overlap-range',{'BindingEnergy@LowA=5;HighA=20':.04})]:
   native(label,overrides=dict(baseline,**changes))
  raw,p,spec,keys=native('derivative-base',overrides=baseline)
  e.derivative_domain(p,spec,p._fields)
  def observed(v):
   h=e.histogram(v,spec)
   return jnp.concatenate((h.masses,jnp.array([n.momentum_moment(h,2),e.binding_energy(v)]),e.channel_weights(v,spec)))
  fun=jax.jit(observed);ad=jax.jacfwd(fun)(p);derivatives=[]
  for name in p._fields:
   key=keys[name];value=float(getattr(p,name));scale=max(abs(value),1e-4)
   for factor in (1e-5,3e-6):
    step=scale*factor;pair=[]
    for sign in (-1,1):
     rr,pp,ss,_=native(f'fd-{name}-{factor}-{sign}',overrides=dict(baseline,**{key:value+sign*step}))
     masses=np.array(rr['probabilities']);edges=np.linspace(0,pp.pmax,len(masses)+1)
     moment=np.sum(masses*(edges[1:]**2+edges[1:]*edges[:-1]+edges[:-1]**2)/3)
     fraction=min(1.,rr['fraction']/rr['modifier'])
     pair.append(np.r_[masses,moment,rr['binding'],fraction,1-fraction])
    fd=(pair[1]-pair[0])/(2*step);gradient=np.asarray(getattr(ad,name));error=float(np.max(np.abs(fd-gradient)/(1+np.abs(gradient))))
    if error>3e-6:raise AssertionError((name,step,error))
    derivatives.append(dict(parameter=name,xml_key=key,step=step,max_scaled_error=error));write(out/'progress.json',dict(records=records,derivatives=derivatives))
 summary=dict(passed=True,native_cases=len(records),fresh_native_processes=fresh,max_bin_error=max(x['bin_error'] for x in records),max_scaled_fd_error=max(x['max_scaled_error'] for x in derivatives),records=records,derivatives=derivatives,seconds=time.monotonic()-start,qualification='EffectiveSF conditional histogram, binding and channel probabilities, isotope/range maps; sampled XML variations; no FermiMover cross-section fold')
 write(out/'summary.json',summary);print({k:summary[k] for k in ('passed','native_cases','max_bin_error','max_scaled_fd_error','seconds')},flush=True)
if __name__=='__main__':main()
