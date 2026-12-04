#!/usr/bin/env python3
"""Fresh full-250 AD timing: old direct, RES W-outer, and W-outer plus batching.

All modes use one saved endpoint, native PDFs, all 36 controls and three workers.
Compilation, warm-up and three interleaved timed rounds are separate receipts.
Every actual evaluation gets a new directory and must compute all 250 rows.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from run_all_xml_fit import Evaluator,load_assets
from validation_progress import progress
from genie_diff_scanner.observables import c12
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from genie_diff_scanner.parameters.g21 import CONTROLS

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def loss_gradient(values,jacobian,data):
    sigma=data['error_random_nb_sr_GeV']
    residual=(values.sum(axis=1)-data['xsec_nb_sr_GeV'])/sigma
    gradient=2*np.mean(residual[:,None]*jacobian.sum(axis=1)/sigma[:,None],axis=0)
    return float(np.mean(residual**2)),gradient


def compare(reference,candidate,data):
    rv,rj=reference;value,jac=candidate;sigma=data['error_random_nb_sr_GeV']
    if value.shape!=rv.shape or jac.shape!=rj.shape:
        raise ValueError('Comparison prediction shape changed')
    if not all(np.isfinite(x).all() for x in (rv,rj,value,jac)):
        raise ValueError('Nonfinite prediction is not a parity result')
    dv=np.abs(value-rv)/sigma[:,None];dj=np.abs(jac-rj)/sigma[:,None,None]
    old_loss,old_grad=loss_gradient(rv,rj,data);loss,grad=loss_gradient(value,jac,data)
    difference=float(np.linalg.norm(grad-old_grad));norm=float(np.linalg.norm(old_grad))
    relative=difference/max(norm,1e-12)
    return dict(max_value_sigma=float(dv.max()),max_gradient_sigma=float(dj.max()),
                worst_value=list(map(int,np.unravel_index(dv.argmax(),dv.shape))),
                worst_gradient=list(map(int,np.unravel_index(dj.argmax(),dj.shape))),
                reference_loss=old_loss,loss=loss,loss_difference=abs(loss-old_loss),
                objective_gradient_difference_norm=difference,
                reference_gradient_norm=norm,objective_gradient_relative_error=relative,
                passed=bool(dv.max()<.02 and dj.max()<.02 and relative<.05))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preparation',type=Path,required=True)
    ap.add_argument('--fit',type=Path,required=True,help='Saved endpoint and RES W rules/cache identity')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--level',choices=('coarse','fine'),help='Defaults to fit identity fit_level')
    a=ap.parse_args()
    if a.repeats<1:raise ValueError('At least one complete timed round required')
    a.out.mkdir(parents=True,exist_ok=True)
    fit=json.loads((a.fit/'identity.json').read_text())
    history=json.loads((a.fit/'history.json').read_text())
    if not history:raise ValueError('Fit has no saved endpoint')
    data,model,assets=load_assets(a.preparation)
    if len(data)!=250:raise ValueError('This benchmark requires the complete 250-point dataset')
    for key in ('data','assets','indices'):
        if fit[key]!=assets[key]:raise ValueError('Fit/preparation mismatch: '+key)
    if not fit.get('res_w_rules'):raise ValueError('Fit identity must provide qualified direct RES W rules')
    if not fit.get('compilation_cache'):raise ValueError('Fit identity must provide the common compilation_cache')
    level=a.level or fit['fit_level']
    if level not in fit['rules'] or level not in fit['res_w_rules']:
        raise ValueError('Requested level lacks scalar or RES W rules')
    bound=FitSpec.from_dict(fit['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    z=np.asarray(history[-1]['z'],dtype=np.float64)
    if (z.shape!=(36,) or len(bound.controls)!=36 or
        {c.name for c in bound.controls}!={c.name for c in CONTROLS}):
        raise ValueError('All 36 reviewed XML controls must remain selected')
    if not np.array_equal(np.asarray(bound.centers),np.asarray(fit['centers'])):
        raise ValueError('Saved fit parameter centers do not match this binding')
    guard=NativeKNOConstraints(bound);compatibility=guard.check(z)
    if not compatibility['passed']:raise ValueError('Endpoint fails native GENIE constraints: '+str(compatibility))
    options=dict(derivative_mode='fused',angular_mode='factored',pdf_mode='native')
    modes={
        'old-direct-batch1':dict(batch_size=1,res_w_rules=None),
        'res-w-batch1':dict(batch_size=1,res_w_rules=fit['res_w_rules']),
        'res-w-batch4':dict(batch_size=4,res_w_rules=fit['res_w_rules']),
    }
    sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))}
    sources['scripts/run_all_xml_fit.py']=digest(ROOT/'scripts/run_all_xml_fit.py')
    sources['scripts/validation_progress.py']=digest(ROOT/'scripts/validation_progress.py')
    identity=dict(fit=dict(path=str(a.fit.resolve()),identity=digest(a.fit/'identity.json'),
                          history=digest(a.fit/'history.json'),endpoint_step=history[-1]['step']),
                  preparation=dict(path=str(a.preparation.resolve()),identity=digest(a.preparation/'identity.json')),
                  z=z.tolist(),centers=np.asarray(bound.centers).tolist(),spec=fit['spec'],
                  data=assets['data'],assets=assets['assets'],indices=assets['indices'],
                  rules=fit['rules'],join_strides=fit['join_strides'],level=level,
                  modes=modes,fold_options=options,workers=3,repeats=a.repeats,
                  constraints=guard.receipt(),native_compatibility=compatibility,
                  compilation_cache=str(Path(fit['compilation_cache']).resolve()),
                  sources=sources,driver=digest(__file__),jax=jax.__version__,
                  numpy=np.__version__,python=platform.python_version(),platform=platform.platform(),
                  thresholds=dict(max_value_sigma=.02,max_gradient_sigma=.02,objective_gradient_relative=.05),
                  timing_scope='Full Evaluator.evaluate AD: tensors, shared quantities, topology, kernels, host work and per-point NPZ/receipts; aggregate audit output excluded')
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:
        raise ValueError('Benchmark identity changed; use a fresh output directory')
    save(ip,identity)
    if (a.out/'summary.json').exists():
        print((a.out/'summary.json').read_text(),flush=True);return
    jax.config.update('jax_compilation_cache_dir',identity['compilation_cache'])
    session=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    path=a.out/'calls.json';calls=json.loads(path.read_text()) if path.exists() else []
    evaluators={name:Evaluator(data,model,bound,a.out/name,fit['rules'],workers=3,
                              join_strides=fit['join_strides'],fold_options=options,**settings)
                for name,settings in modes.items()}

    def load_prediction(row):
        prediction=a.out/row['prediction']
        if digest(prediction)!=row['prediction_sha256']:raise ValueError('Prediction checkpoint changed')
        with np.load(prediction) as saved:
            if not np.array_equal(saved['z'],z):raise ValueError('Prediction checkpoint parameters changed')
            return saved['value'],saved['jacobian']

    def evaluate(name,phase,rep=None):
        # A partial prior attempt is preserved. A timing retry must compute all
        # rows anew; resuming its point cache would bias the measured cost.
        parent=a.out/name/(phase if rep is None else f'{phase}-{rep:02d}')
        attempt=0
        while (parent/f'attempt-{attempt:03d}').exists():attempt+=1
        directory=parent/f'attempt-{attempt:03d}';directory.mkdir(parents=True)
        evaluator=evaluators[name];evaluator.out=directory
        save(a.out/'active.json',dict(session=session,mode=name,phase=phase,rep=rep,
                                    directory=str(directory.relative_to(a.out)),status='evaluating'))
        print(f'START {name} {phase} {rep}: fresh full 250-point AD',flush=True)
        started=time.perf_counter()
        values,jacobian=evaluator.evaluate(z,level,True)
        values=np.asarray(values,dtype=np.float64);jacobian=np.asarray(jacobian,dtype=np.float64)
        elapsed=time.perf_counter()-started
        if values.shape!=(250,4) or jacobian.shape!=(250,4,36):
            raise RuntimeError('Expected all four components and all 36 columns for all 250 points')
        if not np.isfinite(values).all() or not np.isfinite(jacobian).all():
            raise RuntimeError('Nonfinite complete prediction')
        timings=[json.loads(line) for line in (directory/'evaluation-timings.jsonl').read_text().splitlines()]
        if len(timings)!=1 or timings[0]['points']!=250 or timings[0]['computed_points']!=250 or not timings[0]['gradient']:
            raise RuntimeError('Timing included cached/missing rows instead of 250 fresh AD computations')
        prediction=directory/'prediction.npz'
        np.savez(prediction,z=z,value=values,jacobian=jacobian)
        loss,gradient=loss_gradient(values,jacobian,data)
        row=dict(session=session,mode=name,phase=phase,rep=rep,seconds=elapsed,
                 evaluation=timings[0],prediction=str(prediction.relative_to(a.out)),
                 prediction_sha256=digest(prediction),loss=loss,
                 objective_gradient_norm=float(np.linalg.norm(gradient)))
        calls.append(row);save(path,calls)
        save(a.out/'active.json',dict(session=session,mode=name,phase=phase,rep=rep,status='checkpointed'))
        print('CHECKPOINT',json.dumps(row),flush=True)
        return (values,jacobian),row

    try:
        with progress('Full 250-point native-constrained AD comparison'):
            warm={};setup={}
            # On resume, each new process still needs a fresh compile/warm
            # phase. Completed timed rounds below are retained and verified.
            for name in modes:
                _,cold=evaluate(name,'compile')
                warm[name],steady=evaluate(name,'warmup')
                setup[name]=dict(compile_and_first_evaluation_seconds=cold['seconds'],
                                 warmup_seconds=steady['seconds'])
            reference=warm['old-direct-batch1']
            parity={name:compare(reference,pair,data) for name,pair in warm.items()}
            parity['batch1-versus-batch4']=compare(warm['res-w-batch1'],warm['res-w-batch4'],data)
            save(a.out/'parity.json',parity)
            if not all(row['passed'] for row in parity.values()):
                raise RuntimeError('Full-value/36-gradient/objective-gradient parity failed; checkpoints retained')
            for rep in range(a.repeats):
                names=list(modes);names=names[rep%len(names):]+names[:rep%len(names)]
                for name in names:
                    prior=[row for row in calls if row['phase']=='timed' and row['mode']==name and row['rep']==rep]
                    if len(prior)>1:raise RuntimeError('Duplicate completed timed checkpoint')
                    if prior:
                        row=prior[0];pair=load_prediction(row)
                        print(f'REUSE verified completed timing {name} round {rep}',flush=True)
                    else:pair,row=evaluate(name,'timed',rep)
                    row['parity']=compare(reference,pair,data)
                    save(path,calls)
                    if not row['parity']['passed']:
                        raise RuntimeError('Timed evaluation changed accepted values/gradients')
            if any(digest(ROOT/name)!=sha for name,sha in sources.items()):
                raise RuntimeError('Sources changed during benchmark; do not accept timings')
            measured={name:[row for row in calls if row['mode']==name and row['phase']=='timed'] for name in modes}
            if any(len(rows)!=a.repeats for rows in measured.values()):raise RuntimeError('Incomplete timing rounds')
            medians={name:float(np.median([row['seconds'] for row in rows])) for name,rows in measured.items()}
            base=medians['old-direct-batch1']
            summary=dict(passed=True,points=250,columns=36,workers=3,repeats=a.repeats,level=level,
                         endpoint_step=history[-1]['step'],native_compatibility=compatibility,
                         setup=setup,parity=parity,
                         modes={name:dict(seconds=[row['seconds'] for row in measured[name]],
                                          median_seconds=medians[name],speedup=base/medians[name],
                                          all_rows_fresh=all(row['evaluation']['computed_points']==250 for row in measured[name]))
                                for name in modes},
                         batching_speedup=medians['res-w-batch1']/medians['res-w-batch4'],
                         timing_sessions=sorted({row['session'] for rows in measured.values() for row in rows}),
                         scope=identity['timing_scope'])
            save(a.out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    finally:
        for evaluator in evaluators.values():
            if evaluator.pool:evaluator.pool.shutdown(wait=True,cancel_futures=True)


if __name__=='__main__':main()
