#!/usr/bin/env python3
"""Native 2D spectral assets, interpolation and normalized joint moments."""
import argparse,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_general as n,nuclear_spectral as s
from genie_diff_scanner.numerics.moving_boundary import gauss_legendre
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,value):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
 if any(os.environ.get(k) for k in ('GXMLPATH','GENIE_REWEIGHT','GENIE_PDG_TABLE')):ap.error('Unset native overrides')
 out=args.output.resolve();binary=ROOT/'out/reference/nuclear_spectral';build=json.loads((ROOT/'out/reference/nuclear-spectral-build.json').read_text())
 if build['source_sha256']!=sha(ROOT/'reference/nuclear_spectral.cxx') or build['binary_sha256']!=sha(binary):ap.error('Rebuild native spectral reference')
 assets={a:GENIE/f'data/evgen/nucl/spectral_functions/benhar-sf-{name}.data' for a,name in ((12,'12c'),(56,'56fe'))}
 sources=[ROOT/'src/genie_diff_scanner/models/nuclear_spectral.py',ROOT/'src/genie_diff_scanner/numerics/moving_boundary.py',Path(__file__),ROOT/'reference/catalogue_json.h',GENIE/'src/Physics/NuclearState/SpectralFunc.cxx',GENIE/'src/Physics/NuclearState/SpectralFunc.h',GENIE/'src/Physics/NuclearState/NuclearModelI.cxx']
 runtime=json.loads((ROOT/'audit/full-port-execution-2026-10-31/nuclear-effective/qualification-v3/derivative-base.receipt.json').read_text())['images']
 identity=dict(build=build,genie_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=GENIE,text=True).strip(),source_hashes={str(p):sha(p) for p in sources},xml_hashes={str(p):sha(p) for p in (GENIE/'config').rglob('*.xml')},assets={str(p):sha(p) for p in assets.values()},runtime={p:sha(p) for p in runtime},jax=jax.__version__,x64=True,gates={'raw_density_absolute':1e-21,'normalized_moment_relative':2e-12,'normalized_moment_absolute':1e-14})
 if identity['genie_commit']!='b230cbdd6b35bedcd0725cd0962a9ff57d58d695':ap.error('Unexpected GENIE source')
 if out.exists():
  if not args.resume or json.loads((out/'identity.json').read_text())!=identity:ap.error('Use a fresh output or matching resume')
 else:out.mkdir(parents=True);write(out/'identity.json',identity)
 checks=[]
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for spectral native/JAX resource lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
  for a,z in ((12,6),(56,26)):
   path=out/f'{a}.json';receipt=out/f'{a}.receipt.json';topology_path=out/f'topology-{a}.json'
   if receipt.exists():
    prior=json.loads(receipt.read_text())
    if prior['sha256']!=sha(path) or any(sha(p)!=h for p,h in prior['images'].items()):raise RuntimeError('Native checkpoint mismatch')
   else:
    if path.exists():raise RuntimeError('Unreceipted output preserved')
    cmd=[str(binary),str(a),str(path)];start=time.monotonic()
    with (out/f'{a}.log').open('w') as log:subprocess.run(cmd,env=dict(os.environ,GENIE=str(GENIE)),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
    raw=json.loads(path.read_text());write(receipt,dict(command=cmd,sha256=sha(path),seconds=time.monotonic()-start,images={p:sha(p) for p in raw['loaded_images'] if Path(p).is_file()}))
   raw=json.loads(path.read_text());topology={k:raw[k] for k in ('a','root_version','triangles','diagonals')};topology_path.write_text(json.dumps(topology,separators=(',',':'))+'\n')
   if sha(topology_path)!=s.TOPOLOGY_SHA[a]:raise AssertionError('Native numerical topology changed')
   grid=s.load(assets[a],topology_path,n.Target(a,z));points=np.array(raw['points']);got=np.array(jax.jit(s.probability)(grid,points[:,0],points[:,1]));error=float(np.max(abs(got-points[:,2])))
   if error>1e-21:raise AssertionError('Native point mismatch')
   rule3,rule5=gauss_legendre(3),gauss_legendre(5);state=s.joint_rule(grid,rule3);moments=np.array(s.moments(grid,rule3));ref=np.array(raw['raw_moments'])/raw['raw_moments'][0];refined=np.array(s.moments(grid,rule5))
   np.testing.assert_allclose(moments,ref,rtol=2e-12,atol=1e-14);np.testing.assert_allclose(moments,refined,rtol=2e-12,atol=1e-14)
   assert bool(state.valid) and np.min(state.weights)>=0 and abs(float(jnp.sum(state.weights))-1)<1e-13
   assert abs(float(state.normalization)/raw['raw_moments'][0]-1)<2e-12
   # This is a strict mathematical bound because interpolation is affine in
   # each triangle with nonnegative barycentric coefficients.
   assert float(jnp.max(grid.density))<=raw['envelope_ceiling']
   assert np.max(got)<=raw['envelope_ceiling']
   # Phase one has no continuous XML controls in SpectralFunc's measure.
   # Transfer derivatives are checked independently within triangle interiors.
   coordinate_checks=[]
   for row in points[::181][:30]:
    p,w,value=map(float,row)
    if not(grid.momentum[0]<p<grid.momentum[-1] and grid.removal[0]<w<grid.removal[-1]):continue
    grad=np.array(jax.grad(lambda x:s.probability(grid,x[0],x[1]))(jnp.array([p,w])))
    for step in (1e-6,3e-7):
     fd=np.array([(float(s.probability(grid,p+step,w))-float(s.probability(grid,p-step,w)))/(2*step),(float(s.probability(grid,p,w+step))-float(s.probability(grid,p,w-step)))/(2*step)])
     if np.max(abs(fd-grad))>1e-16:raise AssertionError('Coordinate derivative mismatch')
     coordinate_checks.append(float(np.max(abs(fd-grad))))
   result=dict(a=a,native_points=len(points),native_triangles=raw['triangles'],raw_point_abs_error=error,raw_normalization=float(state.normalization),normalized_moments=moments.tolist(),native_moment_max_abs_error=float(np.max(abs(moments-ref))),order3_to5_max_abs_error=float(np.max(abs(moments-refined))),coordinate_ad_self_fd_max=max(coordinate_checks),sampler_envelope_ratio=raw['envelope_ceiling']/raw['vertex_maximum'],covariance_p_removal=float(moments[5]-moments[1]*moments[2]),active_measure_xml_coordinates=[])
   checks.append(result);write(out/'progress.json',checks);print('SpectralFunc',a,'points',error,'moment',result['native_moment_max_abs_error'],flush=True)
 summary=dict(passed=True,checks=checks,qualification='native 2D SpectralFunc joint p/removal measure at exact C12/Fe56 assets; ROOT6.40.00 connectivity; no active XML measure scalars; no nuclear cross-section fold',production_assets='Externally supplied raw tables plus exported connectivity; table payload is not bundled')
 write(out/'summary.json',summary)
if __name__=='__main__':main()
