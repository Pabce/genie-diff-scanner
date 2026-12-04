#!/usr/bin/env python3
"""Checkpoint both RES primitive levels for a verified fitting dataset."""
import argparse,json,time
from pathlib import Path
from dataclasses import asdict
import jax
import numpy as np
from run_all_xml_fit import load_assets,ROOT
from genie_diff_scanner.observables import c12,res_cumulative as res
from benchmark_xml_fit import digest,save
from validation_progress import progress


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preparation',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--indices',help='Comma separated data indices, default all')
    ap.add_argument('--subdivisions',type=int,nargs=2,default=[8,16]);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data,_,assets=load_assets(a.preparation)
    points=np.c_[data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))]
    indices=list(range(len(data))) if a.indices is None else list(map(int,a.indices.split(',')))
    if len(set(indices))!=len(indices) or any(i<0 or i>=len(data) for i in indices):raise ValueError('Invalid point indices')
    p=c12.Parameters().inelastic
    settings={'lower':res.Settings(a.subdivisions[0],3,8,6),
              'upper':res.Settings(a.subdivisions[1],4,12,8)}
    ident=dict(data=assets['data'],indices=indices,points=points[indices].tolist(),fixed=np.asarray(res.signature(p)).tolist(),
               settings={k:asdict(v) for k,v in settings.items()},sources=res._source_identity(),driver=digest(__file__))
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=ident:raise ValueError('RES collection identity changed; retain it and choose fresh output')
    save(ip,ident);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    manifest={};start=time.perf_counter()
    with progress('Prepare checkpointed native-histogram RES primitives'):
        for j,i in enumerate(indices):
            for label,setting in settings.items():
                path=a.out/label/f'point-{i:03d}'
                print(f'PREPARE point {i}, {label}, {j+1}/{len(indices)}',flush=True)
                plan=res.prepare_point(p,points[i],path,setting)
                receipt=json.loads((path/'receipt.json').read_text())
                manifest[str(path.relative_to(a.out))]=dict(identity=digest(path/'identity.json'),prepared=receipt['sha256'],bytes=receipt['bytes'])
                del plan
                save(a.out/'progress.json',dict(completed=manifest,elapsed_seconds=time.perf_counter()-start,last_index=i,last_level=label))
            print(f'PREPARED {j+1}/{len(indices)} points; {time.perf_counter()-start:.1f} s elapsed',flush=True)
    save(a.out/'manifest.json',dict(identity=digest(ip),plans=manifest,points=len(indices),bytes=sum(x['bytes'] for x in manifest.values()),elapsed_seconds=time.perf_counter()-start))
    print('COMPLETED RES preparation',len(indices),'points',flush=True)


if __name__=='__main__':main()
