#!/usr/bin/env python3
"""Bounded native fixed-state nuclear LS COM pilot; not yet a nuclear fold."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_qel_com as q,nuclear_general as n,free_weak as w
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);ap.add_argument('--edge-cases',action='store_true');args=ap.parse_args()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 out=args.output.resolve();binary=ROOT/'out/reference/nuclear_qel_com';build=json.loads((ROOT/'out/reference/nuclear-qel-com-build.json').read_text())
 if build['source_sha256']!=sha(ROOT/'reference/nuclear_qel_com.cxx') or build['binary_sha256']!=sha(binary):ap.error('Rebuild native oracle')
 sources=[ROOT/f'src/genie_diff_scanner/models/{name}.py' for name in ('nuclear_qel_com','nuclear_general','free_weak','free_weak_com','elastic_form_factors')]+[ROOT/'reference/catalogue_json.h',Path(__file__)]+[GENIE/f'src/Physics/QuasiElastic/XSection/{name}.cxx' for name in ('QELUtils','NewQELXSec','LwlynSmithQELCCPXSec','LwlynSmithFF','LwlynSmithFFCC')]+[GENIE/'src/Physics/NuclearState/PauliBlocker.cxx',GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',GENIE/'src/Framework/Interaction/InitialState.cxx']
 identity=dict(build=build,sources={str(p):sha(p) for p in sources},genie_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=GENIE,text=True).strip(),xml={str(p):sha(p) for p in (GENIE/'config').rglob('*.xml')},pdg={str(p):sha(p) for p in [*list((GENIE/'data/evgen/catalogues/pdg').glob('*')),Path('/opt/homebrew/Cellar/root/6.40.00/etc/root/pdg_table.txt')] if p.is_file()},jax=jax.__version__,x64=True,scope='Fixed-state direct LS/Dipole/BBA07 COM integrand, not tune dispatch or nuclear average',edge_cases=args.edge_cases)
 if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Unexpected native source')
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Fresh output or matching resume required')
 else:out.mkdir(parents=True);write(out/'identity.json',identity)
 seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if seed:
  previous=json.loads((seed/'identity.json').read_text())
  for key in ('build','genie_commit','xml'):
   if previous[key]!=identity[key]:ap.error('Native reuse identity mismatch: '+key)
  for path,digest in previous['pdg'].items():
   if identity['pdg'].get(path)!=digest:ap.error('Native PDG reuse mismatch')
 rows=[]
 for a,z,probes in ((12,6,(12,-12,14,-14,16,-16)),(40,18,(14,-14))):
  for probe in probes:
   energy=5. if abs(probe)==16 else .8
   for mode in q.BINDING_MODES:
    for momentum in ((0.,0.,0.),(.12,.07,-.13),(-.11,.13,.05)):
     for cosine,phi in ((-.8,.17),(.2,2.1),(.97,4.3)):
      rows.append((probe,a,z,energy,*momentum,.025,1.3,cosine,phi,mode))
 if args.edge_cases:
  rows=[]
  for probe in (12,-12,14,-14,16,-16):
   for mode in q.BINDING_MODES:
    for energy in (.01,.05,.12,.5,3.,10.):
     for momentum,cosine,phi in (((.12,.07,-.13),.97,4.3),((0.,0.,-.2),-.6,.4)):
      rows.append((probe,12,6,energy,*momentum,.025,1.3,cosine,phi,mode))
  for probe in (12,-12):
   for mode in q.BINDING_MODES:
    for energy,momentum in ((.1,(0.,0.,-.3)),(.2,(0.,0.,-.2))):
     rows.append((probe,12,6,energy,*momentum,-.02,1.3,.2,2.1,mode))
 request=''.join(' '.join(map(str,row))+'\n' for row in rows);request_path=out/'states.txt';request_path.write_text(request)
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for nuclear COM native/JAX lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  checks=[]
  for pauli in (0,1):
   path=out/f'pauli-{pauli}.jsonl';receipt=out/f'pauli-{pauli}.receipt.json';cmd=[str(binary),str(request_path),str(path),str(pauli)]
   if seed and not receipt.exists() and (seed/receipt.name).exists():
    prior=json.loads((seed/receipt.name).read_text())
    if prior['request_sha256']!=sha(request_path) or prior['command'][0]!=cmd[0] or prior['command'][3:]!=cmd[3:] or prior['output_sha256']!=sha(seed/path.name) or any(sha(p)!=h for p,h in prior['images'].items()):raise RuntimeError('Native reuse inputs/output/runtime mismatch')
    shutil.copyfile(seed/path.name,path);shutil.copyfile(seed/f'pauli-{pauli}.log',out/f'pauli-{pauli}.log');write(receipt,dict(prior,command=cmd,reused_from=str(seed)))
   if receipt.exists():
    old=json.loads(receipt.read_text())
    if old['command']!=cmd or old['request_sha256']!=sha(request_path) or old['output_sha256']!=sha(path) or any(sha(p)!=h for p,h in old['images'].items()):raise RuntimeError('Native checkpoint changed')
   else:
    if path.exists():raise RuntimeError('Unreceipted output preserved')
    with (out/f'pauli-{pauli}.log').open('w') as log:subprocess.run(cmd,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
    metadata=json.loads(path.read_text().splitlines()[0]);write(receipt,dict(command=cmd,request_sha256=sha(request_path),output_sha256=sha(path),images={p:sha(p) for p in metadata['loaded_images'] if Path(p).is_file()}))
   records=[json.loads(line) for line in path.read_text().splitlines()];meta=records[0];p={k:float(v['value']) for r in ('elastic_registry','axial_registry','registry') for k,v in meta[r].items() if k in w.cc_parameter_keys()};assert set(p)==set(w.cc_parameter_keys());groups={}
   for row in records[1:]:groups.setdefault((row['a'],row['z'],row['probe'],row['binding_mode']),[]).append(row)
   for (a,z,probe,mode),group in groups.items():
    spec=q.Spec(n.Target(a,z,probe>0),probe,mode,bool(pauli));mi=meta['masses'][str(2112 if probe>0 else 2212)];mf=meta['masses'][str(2212 if probe>0 else 2112)];ml=meta['masses'][str(abs(probe)-1)]
    states=q.State(*(jnp.array([r[name] for r in group]) for name in ('momentum','removal_input','nucleus_mass','remnant_mass','isobar_mass','kf_initial','kf_final','pauli_kf')));energy,cosine,phi=(jnp.array([r[name] for r in group]) for name in ('energy','cosine','phi'))
    options=dict(initial_mass=mi,final_mass=mf,lepton_mass=ml,gf=meta['gf'],pion_mass=meta['pion_mass'],q2_min=meta['q2_min'])
    evaluate=jax.jit(jax.vmap(lambda state,e,c,ph:q.differential(p,state,spec,e,c,ph,**options).total));got=np.array(evaluate(states,energy,cosine,phi));ref=np.array([r['value'] for r in group]);error=float(np.max(abs(got-ref)/np.maximum(abs(ref),1e-25)))
    if error>2e-9:
     write(out/'failure.json',dict(group=[a,z,probe,mode,pauli],got=got.tolist(),native=ref.tolist(),relative_error=error));raise AssertionError('Native fixed-state value mismatch')
    kine=jax.vmap(lambda state,e,c,ph:q.kinematics(state,spec,e,c,ph,initial_mass=mi,final_mass=mf,lepton_mass=ml,q2_min=meta['q2_min']))(states,energy,cosine,phi)
    np.testing.assert_allclose(kine.bound.energy,[r['bound_energy'] for r in group],rtol=0,atol=1e-13);np.testing.assert_allclose(kine.bound.removal,[r['bound_removal'] for r in group],rtol=0,atol=1e-13)
    constructed=np.array([r['lepton'][3]>0 for r in group])
    for key in ('lepton','recoil','q2','q2_tilde','q0_tilde'):np.testing.assert_allclose(np.array(getattr(kine,key))[constructed],np.array([r[key] for r in group])[constructed],rtol=3e-10,atol=2e-13)
    delta=np.array(kine.pstar*kine.lepton[:,3]*kine.recoil[:,3]/kine.sqrt_s);np.testing.assert_allclose(delta[constructed],np.array([r['delta_factor'] for r in group])[constructed],rtol=2e-11,atol=2e-14)
    checks.append(dict(a=a,z=z,probe=probe,mode=mode,pauli=pauli,points=len(group),max_relative_error=error,nonzero=int(np.sum(ref>0))));write(out/'progress.json',checks);print('Nuclear COM',a,probe,mode,'Pauli',pauli,'max relative',error,flush=True)
  write(out/'summary.json',dict(passed=True,points=sum(c['points'] for c in checks),max_relative_error=max(c['max_relative_error'] for c in checks),checks=checks,scope=identity['scope'],xml_derivatives_qualified=False,nuclear_total_qualified=False))
if __name__=='__main__':main()
