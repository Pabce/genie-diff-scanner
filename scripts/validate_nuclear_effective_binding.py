#!/usr/bin/env python3
"""Direct FermiMover energy checks; native event record only, no event campaign."""
import fcntl,hashlib,json,os,subprocess,time,argparse,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_effective as e
ROOT=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args();out=args.output.resolve()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 source=ROOT/'reference/nuclear_effective_binding.cxx';binary=ROOT/'out/reference/nuclear_effective_binding';build=json.loads((ROOT/'out/reference/nuclear-effective-binding-build.json').read_text())
 if sha(source)!=build['source_sha256'] or sha(binary)!=build['binary_sha256']:ap.error('Rebuild binding reference')
 runtime=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-radial/qualification-v3/runtime-images.json').read_text())['hashes']
 if any(sha(p)!=h for p,h in runtime.items()):ap.error('Native runtime changed')
 genie=Path('/Users/pbarham/opt/genie-dev');paths=[genie/'src/Physics/NuclearState/FermiMover.cxx',genie/'src/Physics/NuclearState/FermiMover.h',genie/'data/evgen/catalogues/pdg/genie_pdg_table.txt']+list((genie/'config').rglob('*.xml'))
 identity=dict(build=build,runtime=runtime,files={str(p):sha(p) for p in paths},module_sha256=sha(ROOT/'src/genie_diff_scanner/models/nuclear_effective.py'),validator_sha256=sha(Path(__file__)))
 if out.exists():
  if json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output')
 else:out.mkdir(parents=True);write(out/'identity.json',identity)
 seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if seed:
  prior=json.loads((seed/'identity.json').read_text())
  if any(prior[k]!=identity[k] for k in ('build','runtime','files')):ap.error('Native reuse identity mismatch')
 p=e.Parameters(1.,.65,2.12,.7366,12.94,10.62,197.,9.94,4.36e-5,.0125,.808,1.18);checks=[]
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for native binding resource lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  for neutron in (0,1):
   for channel in (0,1):
    for force in (0,1):
     for offset in (.0125,.0125-1e-6,.0125+1e-6):
      label=f'{neutron}-{channel}-{force}-{offset}';path=out/(label+'.json');receipt=out/(label+'.receipt.json')
      cmd=[str(binary),str(neutron),str(channel),str(force),str(offset),str(path)]
      if seed and not receipt.exists() and (seed/receipt.name).exists():
       prior=json.loads((seed/receipt.name).read_text())
       if prior['command'][:-1]!=cmd[:-1] or prior['sha256']!=sha(seed/path.name):raise RuntimeError('Native reuse mismatch')
       shutil.copyfile(seed/path.name,path);shutil.copyfile(seed/(label+'.log'),out/(label+'.log'))
       write(receipt,dict(prior,reused_from=str(seed)))
      if receipt.exists():
       saved=json.loads(receipt.read_text())
       if saved['sha256']!=sha(path) or any(sha(p)!=h for p,h in saved['images'].items()):raise RuntimeError('Corrupt binding checkpoint')
      else:
       if path.exists():raise RuntimeError('Unreceipted output preserved')
       start=time.monotonic()
       with (out/(label+'.log')).open('w') as log:subprocess.run(cmd,env=dict(os.environ,GENIE=str(genie)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
       images={p:sha(p) for p in json.loads(path.read_text())['loaded_images'] if Path(p).is_file()}
       write(receipt,dict(command=cmd,sha256=sha(path),seconds=time.monotonic()-start,images=images))
      raw=json.loads(path.read_text());s=np.array(raw['samples']);energy=np.asarray(e.initial_energies(p._replace(binding=offset),s[:,0],*raw['masses'],force_momentum_dependent=bool(force)))[:,channel]
      error=float(np.max(abs(energy-s[:,1])))
      if error>2e-14:raise AssertionError((label,error))
      checks.append(dict(label=label,error=error,native_channel_types=sorted(set(s[:,3].tolist()))));print('Native binding',label,error,flush=True)
     low=np.array(json.loads((out/f'{neutron}-{channel}-{force}-{.0125-1e-6}.json').read_text())['samples']);high=np.array(json.loads((out/f'{neutron}-{channel}-{force}-{.0125+1e-6}.json').read_text())['samples'])
     if not np.array_equal(low[:,0],high[:,0]):raise AssertionError('Changed momentum in binding-only override')
     derivative=(high[:,1]-low[:,1])/(2e-6);expected=-1 if channel==0 or force else -2
     if np.max(abs(derivative-expected))>2e-9:raise AssertionError('Native binding derivative mismatch')
 write(out/'summary.json',dict(passed=True,native_cases=len(checks),checks=checks,max_energy_error=max(x['error'] for x in checks),binding_derivatives='Native paired identical-momentum FD equals -1 for 1p1h/forced momentum dependence, -2 for 2p2h',scope='direct KickHitNucleon binding; no remnant emission, acceptance or cross-section claim'))
if __name__=='__main__':main()
