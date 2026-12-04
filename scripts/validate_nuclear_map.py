#!/usr/bin/env python3
"""Independent native map routing, child resolution and unmodified Prob semantics."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.models import nuclear_map as m,nuclear_general as n,nuclear_spectral as sf,nuclear_spectral1d as sf1d
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def flat(registry):return {k:v['value'] for k,v in registry.items()}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 out=args.output.resolve();binary=ROOT/'out/reference/nuclear_map';build=json.loads((ROOT/'out/reference/nuclear-map-build.json').read_text())
 if build['source_sha256']!=sha(ROOT/'reference/nuclear_map.cxx') or build['binary_sha256']!=sha(binary):ap.error('Rebuild native map reference')
 sources=[ROOT/f'src/genie_diff_scanner/models/{name}.py' for name in ('nuclear_map','nuclear_general','nuclear_effective','nuclear_spectral','nuclear_spectral1d')]+[ROOT/'src/genie_diff_scanner/numerics/cubic.py',Path(__file__),ROOT/'reference/catalogue_json.h']+[GENIE/f'src/Physics/NuclearState/{name}.{suffix}' for name in ('NuclearModelMap','NuclearModelI','LocalFGM','FGMBodekRitchie','EffectiveSF','SpectralFunc','SpectralFunc1d') for suffix in ('cxx','h')]
 data=GENIE/'data/evgen/nucl/spectral_functions';assetpaths=list(data.glob('*.data'))+[ROOT/f'audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1/topology-{a}.json' for a in (12,56)]
 runtime=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/derivative-base.receipt.json').read_text())['images']
 identity=dict(build=build,genie_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=GENIE,text=True).strip(),sources={str(p):sha(p) for p in sources},xml={str(p):sha(p) for p in (GENIE/'config').rglob('*.xml')},assets={str(p):sha(p) for p in assetpaths},runtime={p:sha(p) for p in runtime},jax=jax.__version__,x64=True,gates={'probability_relative':2e-11,'probability_absolute':1e-20,'fermi_absolute':2e-14})
 if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Unexpected GENIE identity')
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Fresh output or matching resume required')
 else:out.mkdir(parents=True);write(out/'identity.json',identity)
 seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if seed:
  previous=json.loads((seed/'identity.json').read_text())
  for key in ('build','genie_commit','xml','assets','runtime'):
   if previous[key]!=identity[key]:ap.error('Native reuse identity mismatch: '+key)
  for path,digest in identity['sources'].items():
   if (path.startswith(str(GENIE)) or path.endswith('/reference/catalogue_json.h')) and previous['sources'].get(path)!=digest:ap.error('Native source reuse mismatch: '+path)

 checks=[];unavailable=[];native_points=0
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for native map/JAX resource lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  assets={}
  for a,z,name in ((12,6,'12c'),(56,26,'56fe')):
   assets[('genie::SpectralFunc',a)]=sf.load(data/f'benhar-sf-{name}.data',ROOT/f'audit/full-port-execution-2026-10-31/nuclear-spectral/qualification-v1/topology-{a}.json',n.Target(a,z))
   assets[('genie::SpectralFunc1d',z)]=sf1d.load(data/f'benhar-sf1dk-{name}.data',data/f'benhar-sf1dw-{name}.data',n.Target(a,z))
  for tune in ('G21_11a_00_000','G18_02a_00_000'):
   for profile in ('baseline','mixed-a','mixed-b'):
    name=f'{tune}-{profile}';path=out/f'{name}.json';receipt=out/f'{name}.receipt.json';cmd=[str(binary),tune,profile,str(path)]
    if seed and not receipt.exists() and (seed/receipt.name).exists():
     old=json.loads((seed/receipt.name).read_text())
     if old['command'][:-1]!=cmd[:-1] or old['sha256']!=sha(seed/path.name) or any(sha(p)!=h for p,h in old['images'].items()):raise RuntimeError('Native reuse input/output/image mismatch')
     shutil.copyfile(seed/path.name,path);shutil.copyfile(seed/f'{name}.log',out/f'{name}.log');write(receipt,dict(old,command=cmd,reused_from=str(seed)))
    if receipt.exists():
     saved=json.loads(receipt.read_text())
     if saved['command']!=cmd or saved['sha256']!=sha(path) or any(sha(p)!=h for p,h in saved['images'].items()):raise RuntimeError('Native checkpoint mismatch')
    else:
     if path.exists():raise RuntimeError('Unreceipted native output preserved')
     start=time.monotonic()
     with (out/f'{name}.log').open('w') as log:subprocess.run(cmd,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
     raw=json.loads(path.read_text());write(receipt,dict(command=cmd,sha256=sha(path),seconds=time.monotonic()-start,images={p:sha(p) for p in raw['loaded_images'] if Path(p).is_file()}))
    raw=json.loads(path.read_text());model=m.ModelMap.from_registry(flat(raw['map_registry']));children={m.Algorithm.read(row['algorithm']):flat(row['child_registry']) for row in raw['rows']}
    for row in raw['rows']:
     target=n.Target(row['a'],row['z'],row['neutron']);selected=model.select(target);assert selected.algorithm==m.Algorithm.read(row['algorithm']);points=np.array(row['points']);np.testing.assert_array_equal(points[:,2],points[:,3]);native_points+=len(points)
     try:child=model.resolve(target,children,global_fermi_table=raw['global_fermi_table'])
     except NotImplementedError as error:
      if selected.algorithm.name!='genie::SpectralFunc' or (target.a,target.z) in ((12,6),(56,26)):raise
      assert np.all(points[:,2]==0.);unavailable.append(dict(profile=name,a=target.a,z=target.z,neutron=target.neutron,selection=selected.key,reason=str(error),native_behavior='zero because no matching 2D asset; production refuses unavailable target'))
      continue
     assert child.model_type==row['model_type'];table=n.load_fermi_table(GENIE/'config/FermiMomentumTables.xml',child.fermi_table);global_kf,local_kf=m.fermi_momenta(child,1.3,table);np.testing.assert_allclose([global_kf,local_kf],[row['fermi'],row['local_fermi']],rtol=0,atol=2e-14)
     asset=assets.get((selected.algorithm.name,target.a if selected.algorithm.name=='genie::SpectralFunc' else target.z));got=np.asarray(m.public_probability(child,points[:,0],points[:,1],1.3,table=table,assets=asset));np.testing.assert_allclose(got,points[:,2],rtol=2e-11,atol=1e-20)
     if selected.algorithm.name=='genie::SpectralFunc1d':
      try:child.require_profile('joint_momentum_removal')
      except NotImplementedError:pass
      else:raise AssertionError('Unqualified sampler measure was promoted')
     checks.append(dict(profile=name,a=target.a,z=target.z,neutron=target.neutron,algorithm=selected.algorithm.name,config=selected.algorithm.config,selected_key=selected.key,model_type=child.model_type,measure=child.probability_measure,profiles=child.profiles,keys=dict(child.keys),max_probability_abs=float(np.max(abs(got-points[:,2]))),global_fermi=float(global_kf),local_fermi=float(local_kf)))
    write(out/'progress.json',dict(checks=checks,unavailable=unavailable));print(name,'passed',len(raw['rows']),'routes',flush=True)
  write(out/'summary.json',dict(passed=True,fixtures=6,native_routing_rows=native_points//14,native_points=native_points,qualified_probability_rows=len(checks),unavailable_asset_rows=unavailable,max_probability_abs=max(c['max_probability_abs'] for c in checks),checks=checks,continuous_map_controls=[],derivative_scope='Map selectors are discrete; resolved child parameters retain JAX dependence. Each family derivative qualification remains separate and no new tune closure is implied.',lifecycle='Fresh immutable maps only; native repeated Configure retains old fRefinedModels entries and is not copied as a physics contract'))
if __name__=='__main__':main()
