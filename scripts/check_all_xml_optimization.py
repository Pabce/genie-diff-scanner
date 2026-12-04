#!/usr/bin/env python3
"""Compare optimized values/Jacobians with the saved pre-optimization run.

The old per-point raw RES/DIS checkpoints are the reference, at exactly the
same initial and endpoint parameter vectors. No old response enters the fit.
"""
import argparse,hashlib,json
from pathlib import Path
import jax
import numpy as np
from run_all_xml_fit import Evaluator,load_assets,refinement,ROOT,evaluator_options
from genie_diff_scanner.observables import c12
from genie_diff_scanner.inference.fit_spec import FitSpec
from benchmark_xml_fit import digest,save
from validation_progress import progress


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','fit','preparation','out'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    previous=json.loads((a.baseline/'identity.json').read_text());current=json.loads((a.fit/'identity.json').read_text())
    for key in ('spec','centers','pdf_floor_branch','data','assets','indices','constraints'):
        if previous[key]!=current[key]:raise ValueError('Changed experiment: '+key)
    for path,sha in current['sources'].items():
        if digest(ROOT/path)!=sha:raise ValueError('Changed optimized model: '+path)
    identity=dict(baseline=digest(a.baseline/'identity.json'),baseline_history=digest(a.baseline/'history.json'),fit=digest(a.fit/'identity.json'),driver=digest(__file__))
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Comparison identity changed')
    save(ip,identity)
    data,model,_=load_assets(a.preparation)
    bound=FitSpec.from_dict(current['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    e=Evaluator(data,model,bound,a.fit,current['rules'],current['workers'],current['join_strides'],**evaluator_options(current))
    jax.config.update('jax_compilation_cache_dir',str(a.fit/'jax-cache'))
    history=json.loads((a.baseline/'history.json').read_text())
    output=a.out/'comparison.json';records=json.loads(output.read_text()) if output.exists() else []
    with progress('Full-data old/new values and all 36 gradient columns'):
        for entry in (history[0],history[-1]):
            z=np.asarray(entry['z']);key=hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()
            rp=a.out/f'refinement-baseline-step-{entry["step"]}.json'
            if any(r['step']==entry['step'] for r in records):
                # A saved parity row does not imply that the following
                # refinement finished. Resume that stage after interruption.
                if not rp.exists():refinement(e,z,rp)
                elif not json.loads(rp.read_text())['passed']:raise RuntimeError('Saved refinement failed')
                continue
            values,jac=e.evaluate(z,'coarse',True);oldv=[];oldg=[]
            for i in range(len(data)):
                with np.load(a.baseline/'evaluations'/'coarse'/key/f'point-{i:03d}.npz') as cache:
                    if not np.array_equal(cache['z'],z):raise ValueError('Baseline cache parameter mismatch')
                    oldv.append(cache['value']);oldg.append(cache['jacobian'])
            dv=abs(values[:,2:]-np.array(oldv)/(2*np.pi))/data['error_random_nb_sr_GeV'][:,None]
            dg=abs(jac[:,2:]-np.array(oldg)/(2*np.pi))/data['error_random_nb_sr_GeV'][:,None,None]
            record=dict(step=entry['step'],points=len(data),columns=len(z),max_value_sigma=float(dv.max()),max_gradient_sigma=float(dg.max()),passed=bool(dv.max()<.02 and dg.max()<.02))
            records.append(record);save(output,records);print('PARITY',record,flush=True)
            if not record['passed']:raise RuntimeError('Old/new comparison failed')
            refinement(e,z,rp)


if __name__=='__main__':main()
