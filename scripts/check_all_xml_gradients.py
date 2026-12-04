#!/usr/bin/env python3
"""Feasible finite differences of all XML columns at three C12 points."""
import argparse,json
from pathlib import Path
import jax
import numpy as np
from run_all_xml_fit import load_assets,Evaluator
from genie_diff_scanner.observables import c12
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from genie_diff_scanner.inference.smooth_branches import SmoothBranches
from benchmark_xml_fit import digest,save
from validation_progress import progress
ROOT=Path(__file__).resolve().parents[1]

def feasible_difference(function,z,index,h):
    delta=np.eye(len(z))[index]*h
    f0=function(z);fp=function(z+delta);fm=function(z-delta)
    if np.isfinite(fp).all() and np.isfinite(fm).all():return (fp-fm)/(2*h),'central'
    if np.isfinite(fp).all():return (-3*f0+4*fp-function(z+2*delta))/(2*h),'forward_second_order'
    if np.isfinite(fm).all():return (3*f0-4*fm+function(z-2*delta))/(2*h),'backward_second_order'
    return np.nan,'no_feasible_stencil'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fit',type=Path,required=True);ap.add_argument('--preparation',type=Path,required=True);ap.add_argument('--step',type=int,default=0);a=ap.parse_args()
    identity=json.loads((a.fit/'identity.json').read_text());history=json.loads((a.fit/'history.json').read_text());z=np.array(next(x['z'] for x in history if x['step']==a.step))
    for path,sha in identity['sources'].items():
        if digest(ROOT/path)!=sha:raise ValueError('Changed model source')
    data,model,_=load_assets(a.preparation);bound=FitSpec.from_dict(identity['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    from run_all_xml_fit import evaluator_options
    evaluator=Evaluator(data,model,bound,a.fit,identity['rules'],join_strides=identity.get('join_strides'),**evaluator_options(identity));guard=NativeKNOConstraints(bound);branches=SmoothBranches(bound,model,evaluator.points);branches.select(z)
    jax.config.update('jax_compilation_cache_dir',str(a.fit/'jax-cache'))
    indices=[50,120,249];level=identity.get('fit_level','fine');out=a.fit/f'finite-difference-step-{a.step}.json';records=[]
    if out.exists():records=json.loads(out.read_text())['columns']
    with progress('Full XML Jacobian finite differences'):
        _,jac=evaluator.evaluate(z,level,True,indices)
        for i,c in enumerate(bound.spec.free):
            if any(r['name']==c.name for r in records):continue
            step=branches.fd_step(i,1e-5)
            fn=lambda x:evaluator.evaluate(x,level,False,indices)[0] if guard.check(x)['passed'] and branches.contains(x) else np.nan
            fd,stencil=feasible_difference(fn,z,i,step)
            error=abs(fd-jac[:,:,i])/data['error_random_nb_sr_GeV'][indices,None]
            records.append(dict(name=c.name,step=step,stencil=stencil,max_error_sigma=float(np.max(error)),passed=bool(np.isfinite(error).all() and error.max()<.002)))
            save(out,dict(indices=indices,level=level,columns=records,passed=len(records)==len(z) and all(r['passed'] for r in records)))
            print('FD',c.name,records[-1]['max_error_sigma'],flush=True)
    if not all(r['passed'] for r in records):raise RuntimeError('Finite differences failed')
if __name__=='__main__':main()
