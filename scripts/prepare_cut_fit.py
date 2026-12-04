#!/usr/bin/env python3
"""Checkpoint native Gaussian measures for a moving-Wcut fit, two orders."""
import argparse,json,time,hashlib,platform
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.observables import c12,cut_density_c12 as cut
from benchmark_xml_fit import digest,save,preparation_proof
from validation_progress import progress

ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--seed',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--indices',help='Comma-separated point indices; default all');a=ap.parse_args()
 seed=json.loads((a.seed/'identity.json').read_text());p=c12.Parameters()
 if seed['parameters']!=json.loads(json.dumps(jax.tree.map(float,p))):raise ValueError('Parameter mismatch')
 for path,sha in seed['assets'].items():
  if digest(path)!=sha:raise ValueError('Asset changed: '+path)
 if digest(seed['data']['path'])!=seed['data']['sha256']:raise ValueError('Data changed')
 data=np.genfromtxt(seed['data']['path'],delimiter=',',names=True)
 indices=list(map(int,a.indices.split(','))) if a.indices else list(range(len(data)))
 orders=[dict(momentum=4,order=6,width=.01,phi=8),dict(momentum=8,order=10,width=.005,phi=12)]
 identity=dict(seed_identity=digest(a.seed/'identity.json'),data=seed['data'],assets=seed['assets'],parameters=seed['parameters'],orders=orders,indices=indices,
 source={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))},driver=digest(__file__),jax=jax.__version__,platform=platform.platform())
 a.out.mkdir(parents=True,exist_ok=True);ip=a.out/'identity.json'
 if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Preparation identity mismatch')
 if not ip.exists() and any(a.out.iterdir()):raise ValueError('Unidentified output')
 save(ip,identity);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
 model,_=c12.load(next(Path(x).parent for x in seed['assets'] if x.endswith('MEC_EM.dat')),next(x for x in seed['assets'] if x.endswith('.LHgrid')),qe_asset_policy='g21_verified_zero_tail')
 for level,order in enumerate(orders):
  folder=a.out/f'level-{level}';folder.mkdir(exist_ok=True)
  for i in indices:
   path=folder/f'point-{i:03d}.npz';receipt=path.with_suffix('.json')
   if path.exists() and receipt.exists():
    if digest(path)!=json.loads(receipt.read_text())['sha256']:raise ValueError('Corrupt checkpoint')
    print(f'Reuse level {level}, point {i}',flush=True);continue
   if path.exists():path.rename(path.with_suffix(f'.unreceipted-{time.time_ns()}'))
   row=data[i];point=np.array([row['E_GeV'],row['E_GeV']-row['omega_GeV'],np.cos(np.deg2rad(row['theta_deg']))]);start=time.perf_counter()
   print(f'Prepare level {level}, point {i+1}/{len(data)}',flush=True)
   with progress(f'Native cut measure {level}:{i}'):result=cut.prepare_point(model,p,point,**order)
   cut.save_point(path,result);save(receipt,dict(seconds=time.perf_counter()-start,sha256=digest(path),point=point.tolist(),index=i))
   print(f'Saved level {level}, point {i}, {time.perf_counter()-start:.2f} s',flush=True)
 print('Preparation complete',flush=True)

if __name__=='__main__':main()
