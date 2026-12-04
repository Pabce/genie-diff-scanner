#!/usr/bin/env python3
"""Checkpointed feasible directional derivatives of the complete XML fit.

Directions are generated in scaled fit coordinates and projected once. Finite
differences then follow the resulting straight direction, without projecting
individual stencil points or changing the selected smooth branch.
"""
import argparse,json
from pathlib import Path
import jax
import numpy as np
from run_all_xml_fit import load_assets,Evaluator,evaluator_options
from genie_diff_scanner.observables import c12
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from genie_diff_scanner.inference.smooth_branches import SmoothBranches
from benchmark_xml_fit import digest,save
from validation_progress import progress

ROOT=Path(__file__).resolve().parents[1]


def projected_directions(z,project,feasible,count=3,seed=20261030,proposal_step=1e-3):
    """Reproducible unit directions toward independently projected proposals."""
    z=np.asarray(z,dtype=float)
    if not feasible(z):raise ValueError('Directional derivative origin is infeasible')
    if count<1 or not np.isfinite(proposal_step) or proposal_step<=0:
        raise ValueError('Positive direction count and proposal step required')
    rng=np.random.default_rng(seed);result=[]
    for index in range(count):
        raw=rng.normal(size=len(z));raw/=np.linalg.norm(raw)
        for shrink in range(24):
            distance=proposal_step*2.**-shrink
            try:target=np.asarray(project(z+distance*raw),dtype=float)
            except ValueError:continue
            delta=target-z;length=float(np.linalg.norm(delta))
            if np.isfinite(length) and length>1e-13 and feasible(target):break
        else:raise ValueError(f'No feasible projected direction {index}')
        result.append(dict(index=index,raw_direction=raw.tolist(),direction=(delta/length).tolist(),
                           projection_step=distance,projected_distance=length,projection_shrinks=shrink))
    return result


def directional_difference(function,z,direction,h,feasible,*,origin=None,max_shrinks=30,min_h=1e-12):
    """Second-order central or one-sided difference along an unchanged vector.

    Every stencil point must be feasible before it is evaluated. If neither
    second-order stencil fits, halve h. Nonfinite predictions are failures,
    never a reason to substitute a different physics branch.
    """
    z=np.asarray(z,dtype=float);direction=np.asarray(direction,dtype=float)
    if z.shape!=direction.shape or not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction),1.):
        raise ValueError('Expected a finite unit scaled-coordinate direction')
    if not np.isfinite(h) or h<=0 or not feasible(z):raise ValueError('Invalid step or origin')
    for shrink in range(max_shrinks+1):
        step=h*2.**-shrink
        if step<min_h:break
        def available(offset):
            candidate=z+offset*step*direction
            return not np.array_equal(candidate,z) and feasible(candidate)
        plus,minus=available(1),available(-1)
        if plus and minus:offsets=(-1,1);coefficients=(-.5,.5);stencil='central'
        elif plus and available(2):offsets=(0,1,2);coefficients=(-1.5,2.,-.5);stencil='forward_second_order'
        elif minus and available(-2):offsets=(0,-1,-2);coefficients=(1.5,-2.,.5);stencil='backward_second_order'
        else:continue
        samples=[]
        for offset in offsets:
            value=np.asarray(origin if offset==0 and origin is not None else function(z+offset*step*direction))
            if not np.isfinite(value).all():raise ValueError('Nonfinite directional stencil prediction')
            samples.append(value)
        derivative=sum(c*x for c,x in zip(coefficients,samples))/step
        return derivative,dict(h=step,stencil=stencil,one_sided=stencil!='central',
                               shrink_count=shrink,offsets=list(offsets))
    raise ValueError('No feasible second-order directional stencil above minimum h')


def verify_fit(identity,assets):
    """Verify both the numerical evaluator and the selected input preparation."""
    sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))}
    if identity['sources']!=sources:raise ValueError('Changed model source identity')
    if identity['driver']!=digest(ROOT/'scripts/run_all_xml_fit.py'):raise ValueError('Changed fit driver identity')
    if identity['jax']!=jax.__version__:raise ValueError('Changed JAX runtime')
    for key in ('data','assets','indices'):
        if identity[key]!=assets[key]:raise ValueError('Preparation differs from fit: '+key)
    return evaluator_options(identity)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit',type=Path,required=True);ap.add_argument('--preparation',type=Path,required=True)
    ap.add_argument('--step',type=int,default=0);ap.add_argument('--directions',type=int,default=3)
    ap.add_argument('--seed',type=int,default=20261030);ap.add_argument('--h',type=float,default=1e-5)
    ap.add_argument('--indices',type=int,nargs='+',default=[50,120,249]);a=ap.parse_args()
    if a.step<0 or a.directions<1 or not np.isfinite(a.h) or a.h<=0:ap.error('Invalid step, direction count or h')
    identity=json.loads((a.fit/'identity.json').read_text())
    history=json.loads((a.fit/'history.json').read_text());entries=[x for x in history if x['step']==a.step]
    if len(entries)!=1:raise ValueError('Expected exactly one requested history step')
    z=np.asarray(entries[0]['z'],dtype=float)
    data,model,assets=load_assets(a.preparation);options=verify_fit(identity,assets)
    if len(set(a.indices))!=len(a.indices) or any(i<0 or i>=len(data) for i in a.indices):raise ValueError('Invalid point indices')
    bound=FitSpec.from_dict(identity['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    if not np.array_equal(bound.centers,identity['centers']):raise ValueError('Fit centers changed')
    guard=NativeKNOConstraints(bound)
    if guard.receipt()!=identity['constraints']:raise ValueError('Native compatibility policy changed')
    points=np.c_[data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))]
    branches=SmoothBranches(bound,model,points);branches.select(z)
    feasible=lambda x:guard.check(x)['passed'] and branches.contains(x)
    project=lambda x:guard.project(branches.project(guard.project(x)))
    directions=projected_directions(z,project,feasible,a.directions,a.seed)
    for row in directions:
        # Bound each coordinate displacement by its selected branch width.
        row['requested_h']=min([a.h]+[branches.fd_step(i,a.h*abs(d))/abs(d)
                                     for i,d in enumerate(row['direction']) if d!=0])
    level=identity.get('fit_level','fine');limit=.002
    out=a.fit/f'directional-step-{a.step}';out.mkdir(exist_ok=True)
    check_identity=dict(fit_identity=digest(a.fit/'identity.json'),history_entry=entries[0],
                        preparation_identity=digest(a.preparation/'identity.json'),
                        checker=digest(__file__),fit_driver=identity['driver'],
                        helpers={name:digest(ROOT/'scripts'/name) for name in ('benchmark_xml_fit.py','validation_progress.py')},
                        sources=identity['sources'],jax=jax.__version__,numpy=np.__version__,
                        indices=a.indices,level=level,seed=a.seed,h=a.h,limit_sigma=limit,
                        coordinate_names=[c.name for c in bound.spec.free],directions=directions)
    ip=out/'identity.json';report=out/'results.json'
    if ip.exists() and json.loads(ip.read_text())!=check_identity:raise ValueError('Directional checkpoint identity changed')
    if not ip.exists() and any(out.iterdir()):raise ValueError('Unidentified directional checkpoint')
    save(ip,check_identity)
    records=json.loads(report.read_text())['directions'] if report.exists() else []
    expected={x['index'] for x in directions}
    if len({x['index'] for x in records})!=len(records) or any(x['index'] not in expected for x in records):
        raise ValueError('Malformed directional checkpoint records')
    evaluator=Evaluator(data,model,bound,a.fit,identity['rules'],join_strides=identity.get('join_strides'),**options)
    jax.config.update('jax_compilation_cache_dir',str(a.fit/'jax-cache'))
    sigma=data['error_random_nb_sr_GeV'][a.indices,None]
    if not np.isfinite(sigma).all() or np.any(sigma<=0):raise ValueError('Positive point errors required')
    with progress('Feasible all-XML directional derivatives'):
        values,jacobian=evaluator.evaluate(z,level,True,a.indices)
        for direction in directions:
            index=direction['index']
            if any(r['index']==index and r.get('status')=='completed' for r in records):continue
            records=[r for r in records if r['index']!=index]
            row=dict(**direction,status='running',passed=False);records.append(row)
            save(report,dict(indices=a.indices,level=level,directions=records,passed=False))
            try:
                vector=np.asarray(direction['direction'])
                analytic=np.einsum('pcj,j->pc',jacobian,vector)
                numerical,stencil=directional_difference(lambda x:evaluator.evaluate(x,level,False,a.indices)[0],
                                                         z,vector,direction['requested_h'],feasible,origin=values)
                error=abs(numerical-analytic)/sigma
                row.update(status='completed',**stencil,analytic=analytic.tolist(),numerical=numerical.tolist(),
                           error_sigma=error.tolist(),max_error_sigma=float(error.max()),
                           native_stencil=[guard.check(z+offset*stencil['h']*vector) for offset in stencil['offsets']],
                           passed=bool(np.isfinite(error).all() and error.max()<=limit))
            except Exception as exc:
                row.update(status='failed',error_type=type(exc).__name__,error=str(exc))
                save(report,dict(indices=a.indices,level=level,directions=records,passed=False));raise
            passed=len(records)==len(directions) and all(r['passed'] for r in records)
            save(report,dict(indices=a.indices,level=level,directions=records,passed=passed))
            print(f'Direction {index}: {row["stencil"]}, h={row["h"]:.6g}, max error={row["max_error_sigma"]:.6g} sigma, passed={row["passed"]}',flush=True)
    if len(records)!=len(directions) or not all(r['passed'] for r in records):raise RuntimeError('Directional derivatives failed')


if __name__=='__main__':main()
