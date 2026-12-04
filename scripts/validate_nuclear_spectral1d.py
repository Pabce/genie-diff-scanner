#!/usr/bin/env python3
"""Lock native SF1d public probability, correlated removal and explicit projections."""
import argparse,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_general as n,nuclear_spectral1d as s
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
PROFILE='native_public_probability'
def write(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def extrema(asset):
 """All extrema of the actual native interval polynomial, ignoring endpoint jumps."""
 x=np.array(asset.spline.knots);y=np.array(asset.values);cs=np.array(asset.spline.coefficients);points=[]
 for i,c in enumerate(cs):
  h=x[i+1]-x[i]
  if min(abs(y[i]),abs(y[i+1]))<.001*np.finfo(float).eps:
   points.extend([max(y[i],y[i+1]),0.]);continue
  ts=[0.,h]
  for root in np.roots([3*c[3],2*c[2],c[1]]):
   if abs(root.imag)<1e-13 and 0<root.real<h:ts.append(float(root.real))
  points.extend([float(np.polynomial.polynomial.polyval(t,c)) for t in ts])
 return dict(minimum=min(points),maximum=max(points),method='All quadratic derivative roots and one-sided endpoints of each actual wrapper polynomial')
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--reuse-native-from',type=Path);args=ap.parse_args()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 out=args.output.resolve();binary=ROOT/'out/reference/nuclear_spectral1d';build=json.loads((ROOT/'out/reference/nuclear-spectral1d-build.json').read_text())
 if build['source_sha256']!=sha(ROOT/'reference/nuclear_spectral1d.cxx') or build['binary_sha256']!=sha(binary):ap.error('Rebuild native SF1d reference')
 paths={z:[GENIE/f'data/evgen/nucl/spectral_functions/benhar-sf1d{v}-{name}.data' for v in ('k','w')] for z,name in ((6,'12c'),(26,'56fe'))}
 sources=[ROOT/'src/genie_diff_scanner/models/nuclear_spectral1d.py',ROOT/'src/genie_diff_scanner/models/nuclear_general.py',ROOT/'src/genie_diff_scanner/numerics/cubic.py',ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py',Path(__file__),ROOT/'reference/catalogue_json.h',GENIE/'src/Physics/NuclearState/SpectralFunc1d.cxx',GENIE/'src/Physics/NuclearState/SpectralFunc1d.h',GENIE/'src/Physics/NuclearState/NuclearModelI.cxx',GENIE/'src/Framework/Numerical/Spline.cxx',GENIE/'src/Framework/Numerical/Spline.h',GENIE/'src/Framework/Numerical/MathUtils.cxx']
 runtime=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/derivative-base.receipt.json').read_text())['images']
 identity=dict(build=build,genie_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=GENIE,text=True).strip(),sources={str(p):sha(p) for p in sources},xml={str(p):sha(p) for p in (GENIE/'config').rglob('*.xml')},assets={str(p):sha(p) for pair in paths.values() for p in pair},runtime={p:sha(p) for p in runtime},jax=jax.__version__,x64=True,profile=PROFILE,gates={'points_abs':2e-12,'moments_rtol':2e-10,'moments_atol':2e-13,'fd_scaled':2e-7})
 if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Unexpected GENIE source')
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use fresh output or exact matching resume')
 else:out.mkdir(parents=True);write(out/'identity.json',identity)
 seed=args.reuse_native_from.resolve() if args.reuse_native_from else None
 if seed:
  previous=json.loads((seed/'identity.json').read_text())
  for key in ('build','genie_commit','xml','assets','runtime'):
   if previous[key]!=identity[key]:ap.error('Native reuse identity mismatch: '+key)
  for path,digest in identity['sources'].items():
   if (path.startswith(str(GENIE)) or path.endswith('/reference/catalogue_json.h')) and previous['sources'].get(path)!=digest:ap.error('Native source reuse mismatch: '+path)

 records={};assets={};checks=[];fds=[]
 for a,z in ((12,6),(56,26)):assets[z]=s.load(*paths[z],n.Target(a,z))
 configs={f'{a}-c{cut}-r{rem}':dict(a=a,z=z,cut=cut,rem=rem,cutoff=.6537,removal=.0317) for a,z in ((12,6),(56,26)) for cut in (0,1) for rem in (0,1)}
 bases=list(configs)
 for base in bases:
  cfg=configs[base]
  for name,active in (('cutoff',cfg['cut']),('removal',cfg['rem'])):
   if active:
    for step in (1e-5,3e-6):
     for sign in (-1,1):configs[f'{base}-{name}-{step}-{sign}']=dict(cfg,**{name:cfg[name]+sign*step})
   else:configs[f'{base}-{name}-inactive']=dict(cfg,**{name:cfg[name]+.017})
 for a,z in ((13,6),(54,26)):configs[f'isotope-{a}']=dict(a=a,z=z,cut=1,rem=1,cutoff=.6537,removal=.0317)
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for SF1d native/JAX resource lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  for index,(name,cfg) in enumerate(configs.items()):
   path=out/f'{name}.json';receipt=out/f'{name}.receipt.json';cmd=[str(binary),*[str(cfg[k]) for k in ('a','z','cut','rem','cutoff','removal')],str(path)]
   if seed and not receipt.exists() and (seed/receipt.name).exists():
    old=json.loads((seed/receipt.name).read_text())
    if old['command'][:-1]!=cmd[:-1] or old['sha256']!=sha(seed/path.name) or any(sha(p)!=h for p,h in old['images'].items()):raise RuntimeError('Native reuse input/output/image mismatch')
    shutil.copyfile(seed/path.name,path);shutil.copyfile(seed/f'{name}.log',out/f'{name}.log');write(receipt,dict(old,command=cmd,reused_from=str(seed)))
   if receipt.exists():
    prior=json.loads(receipt.read_text())
    if prior['command']!=cmd or prior['sha256']!=sha(path) or any(sha(p)!=h for p,h in prior['images'].items()):raise RuntimeError('Native checkpoint mismatch')
   else:
    if path.exists():raise RuntimeError('Unreceipted output preserved')
    start=time.monotonic()
    with (out/f'{name}.log').open('w') as log:subprocess.run(cmd,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
    raw=json.loads(path.read_text());write(receipt,dict(command=cmd,sha256=sha(path),seconds=time.monotonic()-start,images={p:sha(p) for p in raw['loaded_images'] if Path(p).is_file()}))
   raw=json.loads(path.read_text());registry={k:v['value'] for k,v in raw['registry'].items()};p,spec,keys=s.resolve(registry,n.Target(cfg['a'],cfg['z']));asset=assets[cfg['z']];points=np.array(raw['points']);got=np.asarray(jax.jit(lambda q:s.probability(asset,p,q,spec))(points[:,0]));err=float(np.max(abs(got-points[:,1])))
   if err>2e-12:raise AssertionError(f'Point mismatch {name}: {err}')
   np.testing.assert_allclose(s.spline_value(asset.removal,points[:,0]),points[:,2],rtol=1e-11,atol=2e-13)
   samples=np.array(raw['samples']);np.testing.assert_allclose(s.removal_energy(asset,p,samples[:,0],spec),samples[:,1],rtol=1e-11,atol=2e-13)
   state=s.public_shape_rule(asset,p,spec,gauss_legendre(5),measure_profile=PROFILE);mom=np.asarray(s.public_shape_moments(asset,p,spec,gauss_legendre(5),measure_profile=PROFILE));ref=np.array(raw['raw_moments'][:6])/raw['raw_moments'][0];refined=np.asarray(s.public_shape_moments(asset,p,spec,gauss_legendre(8),measure_profile=PROFILE))
   np.testing.assert_allclose(mom,ref,rtol=2e-10,atol=2e-13);np.testing.assert_allclose(mom,refined,rtol=1e-12,atol=1e-14);assert abs(float(state.normalization)/raw['raw_moments'][0]-1)<2e-10
   records[name]=dict(raw=raw,p=p,spec=spec,asset=asset,mom=mom,keys=keys)
   checks.append(dict(name=name,points=len(points),point_max_abs=err,moment_max_abs=float(np.max(abs(mom-ref))),refinement_max_abs=float(np.max(abs(mom-refined))),normalization=float(state.normalization),native_ceiling=raw['ceiling'],native_dense_maximum=raw['dense_max'],sampler_saturation_mass_fraction=1-raw['raw_moments'][6]/raw['raw_moments'][0]))
   write(out/'progress.json',checks);print(f'SF1d {index+1}/{len(configs)} {name}: point {err:.3g}, moment {checks[-1]["moment_max_abs"]:.3g}',flush=True)
  for base in bases:
   rec=records[base];p,spec,asset=rec['p'],rec['spec'],rec['asset']
   s.derivative_domain(asset,p,spec,('cutoff','removal'))
   jac=np.asarray(jax.jacfwd(lambda theta:s.public_shape_moments(asset,s.Parameters(*theta),spec,gauss_legendre(5),measure_profile=PROFILE))(jnp.array(p)))
   for col,(name,active) in enumerate((('cutoff',spec.use_rfg_cutoff),('removal',spec.use_rfg_removal))):
    if active:
     for step in (1e-5,3e-6):
      plus=np.array(records[f'{base}-{name}-{step}-1']['raw']['raw_moments'][:6]);minus=np.array(records[f'{base}-{name}-{step}--1']['raw']['raw_moments'][:6]);fd=(plus/plus[0]-minus/minus[0])/(2*step);error=float(np.max(abs(jac[:,col]-fd)/np.maximum(1.,abs(fd))))
      if error>2e-7:raise AssertionError(f'Native FD mismatch {base} {name}: {error}')
      fds.append(dict(base=base,key=rec['keys'][name],step=step,ad=jac[:,col].tolist(),native_fd=fd.tolist(),scaled_error=error))
    else:
     other=records[f'{base}-{name}-inactive'];np.testing.assert_array_equal(jac[:,col],0.);np.testing.assert_array_equal(rec['raw']['raw_moments'][:6],other['raw']['raw_moments'][:6])
  positivity={str(z):extrema(a.momentum) for z,a in assets.items()};assert all(v['minimum']>=-1e-14 for v in positivity.values())
  write(out/'derivatives.json',fds);write(out/'positivity.json',positivity)
  summary=dict(passed=True,configurations=len(configs),native_points=sum(c['points'] for c in checks),checks=checks,derivative_comparisons=len(fds),max_scaled_native_fd=max(r['scaled_error'] for r in fds),max_native_moment_abs=max(r['moment_max_abs'] for r in checks),profile=PROFILE,production_scope='Native public Prob/removal and explicitly named normalized public-shape projection only; generated-state law unavailable because native envelope is invalid',sampler_disposition='Do not silently copy ceiling saturation as physics or identify public-shape projection with generated-state measure',positivity=positivity)
  write(out/'summary.json',summary)
if __name__=='__main__':main()
