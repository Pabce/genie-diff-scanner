#!/usr/bin/env python3
"""Native ROOT uniform-axis ULP lookup checks, eager and compiled."""
import argparse,fcntl,hashlib,json,subprocess,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import nuclear_general as n
ROOT=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);args=ap.parse_args();out=args.output.resolve()
 if out.exists():ap.error('Fresh output required')
 out.mkdir(parents=True);binary=ROOT/'out/reference/nuclear_lookup';build=json.loads((ROOT/'out/reference/nuclear-lookup-build.json').read_text())
 if build['source_sha256']!=sha(ROOT/'reference/nuclear_lookup.cxx') or build['binary_sha256']!=sha(binary):ap.error('Rebuild lookup oracle')
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  print('Waiting for ROOT lookup/JAX resource lock',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);cmd=[str(binary),str(out/'native.json')];start=time.monotonic()
  with (out/'native.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
  native=json.loads((out/'native.json').read_text());checks=[]
  for axis in native['axes']:
   count=axis['n'];pmax=axis['pmax'];hist=n.Histogram(jnp.arange(count+1)*pmax/count,jnp.arange(1,count+1,dtype=jnp.float64),jnp.asarray(True),jnp.asarray(1.));points=np.array(axis['points']);expected=np.where((points[:,1]>=1)&(points[:,1]<=count),points[:,1],0.)
   for mode,fun in [('eager',n.bin_probability),('jit',jax.jit(n.bin_probability))]:np.testing.assert_array_equal(fun(hist,points[:,0]),expected,err_msg=mode)
   checks.append(dict(n=count,pmax=pmax,points=len(points),eager_exact=True,jit_exact=True));print('ROOT edge lookup',count,'bins',len(points),'points passed',flush=True)
  result=dict(passed=True,checks=checks,total_points=sum(c['points'] for c in checks),root_version=native['root_version'],command=cmd,native_sha256=sha(out/'native.json'),source_sha256=sha(ROOT/'src/genie_diff_scanner/models/nuclear_general.py'),validator_sha256=sha(Path(__file__)),build=build,images={p:sha(p) for p in native['loaded_images'] if Path(p).is_file()},root_source='https://github.com/root-project/root/blob/v6-40-00/hist/hist/src/TAxis.cxx#L294-L296',seconds=time.monotonic()-start,scope='Lookup only; underlying histogram masses, bin integration and nuclear formulas unchanged')
  (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
