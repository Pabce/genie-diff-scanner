#!/usr/bin/env python3
"""Checkpointed qualification of live RES cumulative integrals.

Compare both primitive levels with the independent legacy angular/direct
quadrature path, then finite-difference every selected coordinate. This is a
component check; full fits retain their separate native KNO/observable guards.
"""
import argparse,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from run_all_xml_fit import load_assets
from benchmark_xml_fit import digest,save
from validation_progress import progress
from genie_diff_scanner.observables import c12,inelastic_c12 as fold,res_cumulative as rc
from genie_diff_scanner.observables.sparse_c12 import SparseFold
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preparation',type=Path,required=True)
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--indices',type=int,nargs='+',default=[50,120,249]);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    identity=json.loads((a.baseline/'identity.json').read_text());history=json.loads((a.baseline/'history.json').read_text())
    data,model,assets=load_assets(a.preparation)
    bound=FitSpec.from_dict(identity['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));guard=NativeKNOConstraints(bound)
    z=np.asarray(history[-1]['z']);points=np.stack([data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))],axis=1)
    settings=(rc.Settings(8,3,8,6),rc.Settings(16,4,12,8));limit=.005
    ident=dict(baseline=digest(a.baseline/'identity.json'),history=digest(a.baseline/'history.json'),data=assets['data'],assets=assets['assets'],indices=a.indices,sources=rc._source_identity(),reference_source=digest(Path(__file__).parents[1]/'src/genie_diff_scanner/observables/sparse_c12.py'),driver=digest(__file__),settings=[rc.asdict(x) for x in settings],reference_rule=[3,28,6,256],reference_angular='legacy',reference_derivatives='jacobian',limit=limit)
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=ident:raise ValueError('RES qualification identity changed')
    save(ip,ident);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    def patch(base,overrides):
        candidate=base.copy()
        for name,target in overrides.items():
            i=next(i for i,c in enumerate(bound.controls) if c.name==name)
            candidate[i]=(target-bound.centers[i])/bound.spec.free[i].scale
        if not guard.check(candidate)['passed']:raise ValueError('Infeasible qualification parameters')
        return candidate
    cases=[('initial',np.asarray(history[0]['z'])),('endpoint',z)]
    cases += [(f'cut-{cut}',patch(z,{'Wcut':cut})) for cut in (1.1,1.2,1.4,1.6)]
    cases += [(f'r0-{radius}',patch(z,{'Wcut':1.4,'NUCL-R0':radius})) for radius in (.8,1.)]
    cases += [(name,patch(z,{name:value})) for name,value in [('MaxNWidthForN0Res',.6),('MaxNWidthForGNRes',.6),('MaxNWidthForN2Res',.4)]]
    challenge=patch(z,{'Wcut':1.4,'NUCL-R0':.8,'MaxNWidthForN0Res':.6})
    cases.append(('combined',challenge))
    records=[]
    with progress('Prepare and qualify live RES primitives'):
        for i in a.indices:
            plans=[rc.CumulativeFold(bound,rc.prepare_point(bound.fixed.inelastic,points[i],a.out/f'point-{i:03d}'/level,setting)) for level,setting in zip(('coarse','fine'),settings)]
            reference=SparseFold(model,bound,fold.rules(3,28,6,256),chunk=16384,component='res',angular_mode='legacy',derivative_mode='jacobian')
            sigma=float(data['error_random_nb_sr_GeV'][i]*2*np.pi)
            path=a.out/f'comparison-{i:03d}.json';rows=json.loads(path.read_text()) if path.exists() else []
            for name,zz in cases:
                if any(row['name']==name for row in rows):continue
                v,g,_=reference.evaluate(zz,points[i],True);levels=[]
                for plan in plans:
                    vv,gg,_=plan.evaluate(zz,points[i],True)
                    levels.append(dict(value=vv.tolist(),max_value_sigma=float(np.max(abs(v-vv))/sigma),max_gradient_sigma=float(np.max(abs(g-gg))/sigma)))
                refinement=rc.compare_levels(*plans,zz,sigma,limit)
                row=dict(name=name,z=zz.tolist(),reference=v.tolist(),levels=levels,refinement=refinement,passed=bool(refinement['passed'] and max(levels[-1]['max_value_sigma'],levels[-1]['max_gradient_sigma'])<limit))
                rows.append(row);save(path,rows);print('RES',i,name,'fine error',levels[-1], 'pass',row['passed'],flush=True)
            fdpath=a.out/f'finite-difference-{i:03d}.json';fdrows=json.loads(fdpath.read_text()) if fdpath.exists() else []
            for label,zz in [('endpoint',z),('combined',challenge)]:
                _,gg,_=plans[-1].evaluate(zz,points[i],True)
                for j,c in enumerate(bound.controls):
                    if any(row['case']==label and row['name']==c.name for row in fdrows):continue
                    h=1e-5;delta=np.eye(len(z))[j]*h
                    if not guard.check(zz+delta)['passed'] or not guard.check(zz-delta)['passed']:raise ValueError('FD stencil left native feasible domain')
                    plus=plans[-1].evaluate(zz+delta,points[i],False)[0]
                    minus=plans[-1].evaluate(zz-delta,points[i],False)[0]
                    error=float(np.max(abs((plus-minus)/(2*h)-gg[:,j]))/sigma)
                    fdrows.append(dict(case=label,name=c.name,h=h,max_error_sigma=error,passed=bool(np.isfinite(error) and error<.002)));save(fdpath,fdrows)
                print('FD all36',i,label,'pass',all(row['passed'] for row in fdrows),flush=True)
            durations=[]
            for _ in range(10):
                start=time.perf_counter();plans[-1].evaluate(z,points[i],True);durations.append(time.perf_counter()-start)
            records.append(dict(index=i,passed=all(x['passed'] for x in rows+fdrows),max_fine_value_sigma=max(x['levels'][-1]['max_value_sigma'] for x in rows),max_fine_gradient_sigma=max(x['levels'][-1]['max_gradient_sigma'] for x in rows),max_fd_sigma=max(x['max_error_sigma'] for x in fdrows),median_seconds=float(np.median(durations)),seconds=durations))
            save(a.out/'summary.json',dict(points=records,passed=all(x['passed'] for x in records)))
    if not all(x['passed'] for x in records):raise RuntimeError('RES primitive qualification failed; preserve numerical evidence')


if __name__=='__main__':main()
