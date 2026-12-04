#!/usr/bin/env python3
"""Checkpointed full-data directional derivatives of the profiled XML fit.

--indices limits reported residual rows only: all profile solves still use the
entire original dataset. Every stencil must keep the same strict active/rank
branch. The native feasible direction is projected once, never at stencil nodes.
"""
import argparse,hashlib,json
from pathlib import Path
import jax
import numpy as np
from run_all_xml_fit import Evaluator,load_assets
from check_all_xml_directions import projected_directions,directional_difference,verify_fit
from genie_diff_scanner.observables import c12
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from genie_diff_scanner.inference.smooth_branches import SmoothBranches
from genie_diff_scanner.inference.profiled_c12 import ProfiledEvaluator
from benchmark_xml_fit import digest,save
from validation_progress import progress

ROOT=Path(__file__).resolve().parents[1]


def signature(receipt):
    return {key:receipt[key] for key in ('differentiable','status','active','rank','outer_indices')}


def require_branch(receipt,expected=None):
    branch=signature(receipt)
    if not branch['differentiable']:
        raise ValueError('Nondifferentiable profile branch: '+json.dumps(branch))
    if expected is not None and branch!=expected:
        raise ValueError('Profile active/rank branch changed: '+json.dumps(dict(expected=expected,actual=branch)))
    return branch


def outer_directions(z,outer,project,feasible,count,seed):
    """Use the existing helper in 33 dimensions, injecting zero scale changes."""
    def embed(x):
        full=z.copy();full[outer]=x;return full
    scales=np.setdiff1d(np.arange(len(z)),outer)
    def project_outer(x):
        full=project(embed(x))
        if not np.array_equal(full[scales],z[scales]):
            raise ValueError('Native projection changed a held profile-scale coordinate')
        return full[outer]
    rows=projected_directions(z[outer],project_outer,lambda x:feasible(embed(x)),count,seed)
    for row in rows:
        row['outer_direction']=row['direction']
        for key in ('direction','raw_direction'):
            full=np.zeros(len(z));full[outer]=row[key];row[key]=full.tolist()
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fit',type=Path,required=True);ap.add_argument('--preparation',type=Path,required=True)
    ap.add_argument('--step',type=int,default=None,help='Saved step; default is the latest endpoint')
    ap.add_argument('--directions',type=int,default=3);ap.add_argument('--seed',type=int,default=20261030)
    ap.add_argument('--h',type=float,default=1e-5)
    ap.add_argument('--indices',type=int,nargs='+',default=None,help='Report only these rows; profiling still uses all data')
    ap.add_argument('--out',type=Path,default=None);a=ap.parse_args()
    if a.step is not None and a.step<0 or a.directions<1 or not np.isfinite(a.h) or a.h<=0:
        ap.error('Invalid step, direction count or h')
    identity=json.loads((a.fit/'identity.json').read_text());history=json.loads((a.fit/'history.json').read_text())
    if not history:raise ValueError('Fit has no saved endpoint')
    if not identity.get('profile_normalizations',False):raise ValueError('Expected a fit with profiled normalizations')
    step=history[-1]['step'] if a.step is None else a.step
    entries=[row for row in history if row['step']==step]
    if len(entries)!=1:raise ValueError('Expected exactly one requested history step')
    entry=entries[0]
    if entry.get('profile_fallback',False):raise ValueError('Saved endpoint uses full-model fallback, not a differentiable profile')
    saved_z=np.asarray(entry['z'],dtype=float)
    data,model,assets=load_assets(a.preparation);options=verify_fit(identity,assets)
    selected=list(range(len(data))) if a.indices is None else a.indices
    if not selected or len(set(selected))!=len(selected) or any(i<0 or i>=len(data) for i in selected):
        raise ValueError('Invalid residual row indices')
    bound=FitSpec.from_dict(identity['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001))
    if not np.array_equal(bound.centers,identity['centers']):raise ValueError('Fit centers changed')
    guard=NativeKNOConstraints(bound)
    if guard.receipt()!=identity['constraints']:raise ValueError('Native compatibility policy changed')
    level=identity.get('fit_level','fine');limit=.002;recombination_limit=1e-9
    cache_directory=identity.get('compilation_cache',str(a.fit/'jax-cache'))
    jax.config.update('jax_compilation_cache_dir',cache_directory)
    out=a.out or a.fit/f'profiled-directional-step-{step}';out.mkdir(parents=True,exist_ok=True)
    helper_names=('check_all_xml_directions.py','benchmark_xml_fit.py','validation_progress.py')
    check_identity=dict(fit_identity=digest(a.fit/'identity.json'),history_entry=entry,
                        preparation_identity=digest(a.preparation/'identity.json'),checker=digest(__file__),
                        fit_driver=identity['driver'],helpers={name:digest(ROOT/'scripts'/name) for name in helper_names},
                        sources=identity['sources'],jax=jax.__version__,numpy=np.__version__,level=level,
                        compilation_cache=cache_directory,reported_indices=selected,profile_indices='all original fit data',
                        full_data_count=len(data),seed=a.seed,h=a.h,direction_count=a.directions,
                        limit_sigma=limit,recombination_limit_sigma=recombination_limit,
                        coordinate_names=[c.name for c in bound.spec.free])
    ip=out/'identity.json';report=out/'results.json'
    if ip.exists() and json.loads(ip.read_text())!=check_identity:raise ValueError('Profile-directional checkpoint identity changed')
    if not ip.exists() and any(out.iterdir()):raise ValueError('Unidentified profile-directional output')
    save(ip,check_identity)
    evaluator=Evaluator(data,model,bound,a.fit,identity['rules'],workers=identity.get('workers',1),
                        join_strides=identity.get('join_strides'),**options)
    evaluator.fit_level=level;profiler=ProfiledEvaluator(evaluator)
    branches=SmoothBranches(bound,model,evaluator.points);branches.select(saved_z)
    feasible=lambda zz:guard.check(zz)['passed'] and branches.contains(zz)
    project=lambda zz:guard.project(branches.project(guard.project(zz)))
    if not feasible(saved_z):raise ValueError('Saved profile endpoint is infeasible')
    cache=out/'evaluations';cache.mkdir(exist_ok=True)

    def evaluate(zz,gradient=False):
        zz=np.asarray(zz,dtype=float)
        if not feasible(zz):raise ValueError('Infeasible profile stencil input')
        key=hashlib.sha256(zz.astype('<f8').tobytes()).hexdigest()+('.ad' if gradient else '.value')
        path=cache/(key+'.npz');rp=cache/(key+'.json')
        if path.exists() and rp.exists():
            receipt=json.loads(rp.read_text())
            if receipt['npz_sha256']!=digest(path):raise ValueError('Corrupt profiled-evaluation checkpoint')
            with np.load(path,allow_pickle=False) as saved:record={name:saved[name] for name in saved.files}
            if not np.array_equal(record['z'],zz):raise ValueError('Profile-evaluation cache collision')
            return record,receipt['profile']
        loss,g,values,jac=profiler.objective(zz,gradient)
        receipt=profiler.receipt
        if not feasible(profiler.last_z):raise ValueError('Reconstructed profile violates native/branch constraints')
        if not np.array_equal(profiler.last_z[profiler.outer_indices],zz[profiler.outer_indices]):
            raise ValueError('Profile solve changed an outer coordinate')
        record=dict(z=zz,fitted_z=profiler.last_z,values=values,loss=np.asarray(loss),residual=profiler.last_solution.residual)
        if gradient:
            record.update(gradient=g,jacobian=jac)
            if profiler.last_outer_jacobian is not None:record['outer_jacobian']=profiler.last_outer_jacobian
        temporary=path.with_suffix('.tmp.npz');np.savez(temporary,**record)
        save(rp,dict(profile=receipt,npz_sha256=digest(temporary)));temporary.replace(path)
        print(f'Profile stencil saved: {key[:12]}, status={receipt["status"]}, active={receipt["active"]}',flush=True)
        return record,receipt

    records=json.loads(report.read_text())['directions'] if report.exists() else []
    expected=set(range(a.directions))
    if len({row['index'] for row in records})!=len(records) or any(row['index'] not in expected for row in records):
        raise ValueError('Malformed direction checkpoint')
    with progress('Full-data profiled residual directional validation'):
        try:
            baseline,base_receipt=evaluate(saved_z,True);base_signature=require_branch(base_receipt)
            if 'outer_jacobian' not in baseline:raise ValueError('Missing analytic profile Jacobian')
            z=baseline['fitted_z'];outer=np.asarray(base_receipt['outer_indices'],dtype=int)
            if not np.allclose(z,saved_z,rtol=0.,atol=1e-7):raise ValueError('Reprofiling changed saved endpoint scales')
            save(out/'baseline-profile.json',dict(profile=base_receipt,branch=base_signature,
                                                 maximum_saved_coordinate_difference=float(np.max(abs(z-saved_z)))))
            raw_values,raw_jac=evaluator.evaluate(z,level,True)
            error=data['error_random_nb_sr_GeV']
            dv=abs(raw_values-baseline['values'])/error[:,None]
            dj=abs(raw_jac-baseline['jacobian'])/error[:,None,None]
            recombination=dict(max_value_sigma=float(dv.max()),max_full_jacobian_sigma=float(dj.max()),
                               worst_value=list(map(int,np.unravel_index(dv.argmax(),dv.shape))),
                               worst_jacobian=list(map(int,np.unravel_index(dj.argmax(),dj.shape))),
                               points=len(data),columns=len(z),native_compatibility=guard.check(z),
                               passed=bool(np.isfinite(dv).all() and np.isfinite(dj).all() and
                                           dv.max()<=recombination_limit and dj.max()<=recombination_limit))
            save(out/'full-model-recombination.json',recombination)
            if not recombination['passed']:raise ValueError('Full-model recombination failed')
            directions=outer_directions(z,outer,project,feasible,a.directions,a.seed)
            for row in directions:
                row['requested_h']=min([a.h]+[branches.fd_step(i,a.h*abs(d))/abs(d)
                                             for i,d in enumerate(row['direction']) if d!=0])
            dp=out/'directions.json'
            if dp.exists() and json.loads(dp.read_text())!=directions:raise ValueError('Projected direction checkpoint changed')
            save(dp,directions)
        except Exception as exc:
            save(out/'baseline-failure.json',dict(passed=False,error_type=type(exc).__name__,error=str(exc)));raise
        for direction in directions:
            index=direction['index']
            if any(row['index']==index and row.get('status')=='completed' for row in records):continue
            records=[row for row in records if row['index']!=index]
            row=dict(**direction,status='running',passed=False,stencil_profiles=[]);records.append(row)
            save(report,dict(reported_indices=selected,full_profile_points=len(data),directions=records,passed=False))
            try:
                vector=np.asarray(direction['direction']);analytic=baseline['outer_jacobian']@vector[outer]
                def at(zz):
                    record,receipt=evaluate(zz)
                    row['stencil_profiles'].append(dict(input_key=receipt['input_key'],profiled_key=receipt['profiled_key'],
                                                       branch=signature(receipt),physical_scales=receipt['physical_scales']))
                    require_branch(receipt,base_signature)
                    return record['residual']
                numerical,stencil=directional_difference(at,z,vector,direction['requested_h'],feasible,
                                                         origin=baseline['residual'])
                delta=abs(numerical[selected]-analytic[selected])
                row.update(status='completed',**stencil,analytic=analytic[selected].tolist(),
                           numerical=numerical[selected].tolist(),error_sigma=delta.tolist(),
                           max_error_sigma=float(delta.max()),full_data_max_error_sigma=float(np.max(abs(numerical-analytic))),
                           native_stencil=[guard.check(z+offset*stencil['h']*vector) for offset in stencil['offsets']],
                           passed=bool(np.isfinite(delta).all() and delta.max()<=limit))
            except Exception as exc:
                row.update(status='failed',error_type=type(exc).__name__,error=str(exc))
                save(report,dict(reported_indices=selected,full_profile_points=len(data),directions=records,passed=False));raise
            passed=len(records)==len(directions) and all(item['passed'] for item in records)
            save(report,dict(reported_indices=selected,full_profile_points=len(data),directions=records,
                             numerical_checks_passed=passed,provenance_verified=False,passed=False))
            print(f'Profile direction {index}: {row["stencil"]}, h={row["h"]:.6g}, max error={row["max_error_sigma"]:.6g} sigma, passed={row["passed"]}',flush=True)
    # A successful record also requires sources/helpers to remain unchanged
    # throughout a potentially long full-dataset validation.
    try:
        verify_fit(identity,assets)
        if digest(__file__)!=check_identity['checker'] or any(digest(ROOT/'scripts'/name)!=sha for name,sha in check_identity['helpers'].items()):
            raise ValueError('Directional checker/helper source changed during validation')
    except Exception as exc:
        save(report,dict(reported_indices=selected,full_profile_points=len(data),directions=records,
                         provenance_verified=False,passed=False,error_type=type(exc).__name__,error=str(exc)));raise
    if len(records)!=len(directions) or not all(row['passed'] for row in records):
        raise RuntimeError('Profile directional derivatives failed')
    save(report,dict(reported_indices=selected,full_profile_points=len(data),directions=records,
                     numerical_checks_passed=True,provenance_verified=True,passed=True))


if __name__=='__main__':main()
