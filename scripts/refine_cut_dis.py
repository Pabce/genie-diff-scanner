#!/usr/bin/env python3
"""Refine pion-threshold DIS panels, preserving verified existing RES work."""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from genie_diff_scanner.observables import c12,cut_density_c12 as cut
from benchmark_xml_fit import digest,save
from validation_progress import progress
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 previous=json.loads((a.source/'identity.json').read_text());source=previous['source']
 archived=a.source/'source-before-dis-refinement/cut_density_c12.py'
 if digest(archived)!=source['src/genie_diff_scanner/observables/cut_density_c12.py']:raise ValueError('RES source archive mismatch')
 for path,sha in source.items():
  if path in ('src/genie_diff_scanner/observables/cut_density_c12.py','src/genie_diff_scanner/numerics/cut_measure.py','src/genie_diff_scanner/inference/preparation.py'):continue
  if digest(ROOT/path)!=sha:raise ValueError('Original physics changed: '+path)
 identity={**previous,'source':{str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))},'driver':digest(__file__),
 'reuse':{'source':str(a.source.resolve()),'identity_sha256':digest(a.source/'identity.json'),'components':['RES Gaussian measure','p=0 atoms','Q2'],
 'proof':'RES preparation branch and all kernel dependencies unchanged; density extra_edges defaults to None. DIS pion support/panels newly integrated.'}}
 a.out.mkdir(parents=True,exist_ok=True);ip=a.out/'identity.json'
 if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Refinement identity mismatch')
 if not ip.exists() and any(a.out.iterdir()):raise ValueError('Unidentified output')
 save(ip,identity)
 for path,sha in identity['assets'].items():
  if digest(path)!=sha:raise ValueError('Asset changed')
 if digest(identity['data']['path'])!=identity['data']['sha256']:raise ValueError('Data changed')
 data=np.genfromtxt(identity['data']['path'],delimiter=',',names=True)
 model,_=c12.load(next(Path(x).parent for x in identity['assets'] if x.endswith('MEC_EM.dat')),next(x for x in identity['assets'] if x.endswith('.LHgrid')),qe_asset_policy='g21_verified_zero_tail');p=c12.Parameters()
 jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
 for level,order in enumerate(identity['orders']):
  folder=a.out/f'level-{level}';folder.mkdir(exist_ok=True)
  for i in identity['indices']:
   path=folder/f'point-{i:03d}.npz';receipt=path.with_suffix('.json')
   if path.exists() and receipt.exists():
    if digest(path)!=json.loads(receipt.read_text())['sha256']:raise ValueError('Bad refined checkpoint')
    print('Reuse',level,i,flush=True);continue
   if path.exists():path.rename(path.with_suffix(f'.unreceipted-{time.time_ns()}'))
   original=a.source/f'level-{level}'/path.name;old_receipt=json.loads(original.with_suffix('.json').read_text())
   if digest(original)!=old_receipt['sha256']:raise ValueError('Bad original RES checkpoint')
   old=cut.load_point(original);point=np.array(old_receipt['point']);start=time.perf_counter();print('Refine DIS',level,i,flush=True)
   with progress(f'DIS pion panels {level}:{i}'):dis=cut.prepare_dis(model,p,point,**order)
   cut.save_point(path,old._replace(dis=dis));save(receipt,dict(index=i,point=point.tolist(),seconds=time.perf_counter()-start,sha256=digest(path),reused_RES_sha256=digest(original)))
   print('Saved DIS',level,i,round(time.perf_counter()-start,2),'s',flush=True)
 print('DIS refinement complete',flush=True)

if __name__=='__main__':main()
