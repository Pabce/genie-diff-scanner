#!/usr/bin/env python3
"""Checkpointed direct W-outer RES qualification against legacy angular folds."""
import argparse,json,time
from pathlib import Path
from dataclasses import asdict
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from run_all_xml_fit import load_assets
from benchmark_xml_fit import digest,save
from validation_progress import progress
from genie_diff_scanner.observables import c12,inelastic_c12 as fold,res_w_c12 as rw
from genie_diff_scanner.observables.sparse_c12 import SparseFold
from genie_diff_scanner.observables import res_cumulative
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preparation',type=Path,required=True);ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--indices',type=int,nargs='+',default=[50,120,249])
    ap.add_argument('--timing-repeats',type=int,default=0);ap.add_argument('--finite-differences',action='store_true')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data,model,assets=load_assets(a.preparation)
    baseline=json.loads((a.baseline/'identity.json').read_text());history=json.loads((a.baseline/'history.json').read_text())
    bound=FitSpec.from_dict(baseline['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));guard=NativeKNOConstraints(bound)
    points=np.c_[data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))]
    rules=[rw.Rules(2,8,4),rw.Rules(3,16,6),rw.Rules(4,24,8)]
    z=np.asarray(history[-1]['z'])
    def patch(overrides):
        zz=z.copy()
        for name,value in overrides.items():
            i=next(i for i,c in enumerate(bound.controls) if c.name==name)
            zz[i]=(value-bound.centers[i])/bound.spec.free[i].scale
        return zz
    cases=[('initial',np.asarray(history[0]['z'])),('old-gn-endpoint',z),
           ('combined',patch({'Wcut':1.4,'NUCL-R0':.8,'MaxNWidthForN0Res':.6})),
           ('cut-1.2',patch({'Wcut':1.2})),('width-general',patch({'MaxNWidthForGNRes':.6})),
           ('width-N2',patch({'MaxNWidthForN2Res':.4}))]
    for _,zz in cases:
        if not guard.check(zz)['passed']:raise ValueError('Infeasible qualification vector')
    sources=res_cumulative._source_identity()|{'res_w_c12.py':digest(rw.__file__),'sparse_c12.py':digest(Path(rw.__file__).with_name('sparse_c12.py'))}
    identity=dict(baseline=digest(a.baseline/'identity.json'),history=digest(a.baseline/'history.json'),data=assets['data'],assets=assets['assets'],
                  sources=sources,driver=digest(__file__),indices=a.indices,cases=[dict(name=name,z=zz.tolist()) for name,zz in cases],
                  rules=[asdict(rule) for rule in rules],reference=[3,28,6,256],reference_angular='legacy',reference_derivatives='fused',
                  limit_sigma=.005,jax=jax.__version__,numpy=np.__version__,finite_differences=a.finite_differences,timing_repeats=a.timing_repeats)
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('RES W-outer qualification identity changed')
    save(ip,identity);jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    path=a.out/'comparisons.json';records=json.loads(path.read_text()) if path.exists() else []
    fdpath=a.out/'finite-differences.json';fds=json.loads(fdpath.read_text()) if fdpath.exists() else []
    folders=[rw.RESWFold(model,bound,rule) for rule in rules]
    reference=SparseFold(model,bound,fold.rules(3,28,6,256),component='res',angular_mode='legacy',derivative_mode='fused')
    with progress('Direct W-outer RES qualification'):
        for index in a.indices:
            point=points[index];sigma=data['error_random_nb_sr_GeV'][index]*2*np.pi
            for name,zz in cases:
                if not any(r['index']==index and r['case']==name for r in records):
                    v,g,_=reference.evaluate(zz,point);rows=[]
                    for direct in folders:
                        start=time.perf_counter();vv,gg,counts=direct.evaluate(zz,point);elapsed=time.perf_counter()-start
                        dv=np.max(abs(vv-v))/sigma;dg=np.max(abs(gg-g))/sigma
                        rows.append(dict(rule=asdict(direct.rules),value=vv.tolist(),value_sigma=float(dv),gradient_sigma=float(dg),
                                         passed=bool(np.isfinite(dv+dg) and max(dv,dg)<.005),seconds=elapsed,nodes=sum(counts)))
                    record=dict(index=index,case=name,reference=v.tolist(),levels=rows);records.append(record);save(path,records)
                    print('W-outer',index,name,[(r['value_sigma'],r['gradient_sigma'],r['passed']) for r in rows],flush=True)
                if a.finite_differences and name in ('old-gn-endpoint','combined'):
                    direct=folders[0];_,jac,_=direct.evaluate(zz,point)
                    for j,control in enumerate(bound.controls):
                        if any(r['index']==index and r['case']==name and r['name']==control.name for r in fds):continue
                        h=1e-5;delta=np.eye(len(zz))[j]*h
                        if not guard.check(zz+delta)['passed'] or not guard.check(zz-delta)['passed']:
                            # Feasible second-order side; actual h and side are recorded.
                            sign=1 if guard.check(zz+2*delta)['passed'] else -1
                            if not guard.check(zz+sign*delta)['passed'] or not guard.check(zz+2*sign*delta)['passed']:raise ValueError('No feasible FD stencil')
                            base=direct.evaluate(zz,point,False)[0];one=direct.evaluate(zz+sign*delta,point,False)[0];two=direct.evaluate(zz+2*sign*delta,point,False)[0]
                            numeric=sign*(-3*base+4*one-two)/(2*h);stencil='forward' if sign==1 else 'backward'
                        else:
                            numeric=(direct.evaluate(zz+delta,point,False)[0]-direct.evaluate(zz-delta,point,False)[0])/(2*h);stencil='central'
                        error=float(np.max(abs(numeric-jac[:,j]))/sigma)
                        fds.append(dict(index=index,case=name,name=control.name,h=h,stencil=stencil,error_sigma=error,passed=bool(np.isfinite(error) and error<.002)));save(fdpath,fds)
                    print('FD',index,name,'completed',flush=True)
        timing=[]
        if a.timing_repeats:
            fast=folders[0];old=SparseFold(model,bound,fold.rules(2,20,4,256),component='res',angular_mode='factored',derivative_mode='fused')
            for index in a.indices:
                for label,direct in [('W-outer',fast),('p-outer',old)]:
                    direct.evaluate(z,points[index]);durations=[]
                    for _ in range(a.timing_repeats):
                        start=time.perf_counter();direct.evaluate(z,points[index]);durations.append(time.perf_counter()-start)
                    timing.append(dict(index=index,backend=label,seconds=durations,median=float(np.median(durations))))
                    save(a.out/'timing.json',timing)
    summary=dict(comparisons=len(records),rules=[dict(rule=asdict(rule),passed=all(r['levels'][k]['passed'] for r in records),
                    max_value_sigma=max(r['levels'][k]['value_sigma'] for r in records),max_gradient_sigma=max(r['levels'][k]['gradient_sigma'] for r in records)) for k,rule in enumerate(rules)],
                 finite_differences=len(fds),fd_passed=all(r['passed'] for r in fds),max_fd_sigma=max([0.]+[r['error_sigma'] for r in fds]))
    save(a.out/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
