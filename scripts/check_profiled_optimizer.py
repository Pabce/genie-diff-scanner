#!/usr/bin/env python3
"""Small synthetic controller/profile smoke fit; no cross-section or speed claim."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from genie_diff_scanner.inference import gauss_newton,trust_region,variable_projection


def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def model(coordinates):
    x=np.linspace(-3.,3.,120);u,v=coordinates;offset=.05+.02*u*u*(x+3)/6
    basis=np.stack([np.exp(-(x-u)**2/.3),np.exp(-(x+1)**2*(1+.2*v)**2/.6),
                    np.exp(-(x-1)**2/np.exp(v))],axis=1)
    derivative=np.zeros((len(x),3,2))
    derivative[:,0,0]=2*(x-u)/.3*basis[:,0]
    derivative[:,1,1]=-2*(x+1)**2*(1+.2*v)*.2/.6*basis[:,1]
    derivative[:,2,1]=(x-1)**2/np.exp(v)*basis[:,2]
    offset_jacobian=np.stack([.04*u*(x+3)/6,np.zeros(len(x))],axis=1)
    return basis/.05,offset/.05,derivative/.05,offset_jacobian/.05


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--trials',type=int,default=20);ap.add_argument('--metric',choices=['identity','sensitivity'],default='identity')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(gauss_newton.__file__),Path(trust_region.__file__),Path(variable_projection.__file__)]
    identity=dict(sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},metric=args.metric,
                  objective='synthetic mean squared residual; three nonnegative scales and two nonlinear coordinates')
    ip=args.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Pilot identity changed')
    save(ip,identity)
    true_basis,true_offset,_,_=model([.4,-.6]);target=true_basis@np.array([1.2,.8,1.1])+true_offset
    target+=.1*np.sin(np.arange(len(target))*.7)
    def profile(z):
        a,o,aj,oj=model(z)
        return variable_projection.solve(a,target,o,basis_jacobian=aj,offset_jacobian=oj)
    checkpoint=args.out/'checkpoint.json'
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text());z=np.array(saved['z']);state=trust_region.State.from_dict(saved['state']);history=saved['history']
    else:z=np.array([-.8,.5]);state=trust_region.State();history=[]
    current=profile(z);initial=current.objective if not history else history[0]['initial_objective']
    for index in range(len(history),args.trials):
        start=time.perf_counter()
        if not current.differentiable:raise RuntimeError('Synthetic active branch is not differentiable')
        metric=gauss_newton.sensitivity_metric(current.profile_jacobian) if args.metric=='sensitivity' else np.ones(len(z))
        proposed=gauss_newton.solve(current.residual,current.profile_jacobian,state.radius,metric=metric,damping=state.damping)
        candidate=np.clip(z+proposed.step,-2.,2.);trial=profile(candidate)
        if 0<=gauss_newton.predicted_reduction(current.residual,current.profile_jacobian,candidate-z)<=trust_region.prediction_floor(current.residual):
            print('Stopped at synthetic prediction precision floor',flush=True);break
        assessment=trust_region.assess(state,current.residual,current.profile_jacobian,candidate-z,trial.residual,
                                       metric=metric,step_damping=proposed.damping)
        state=assessment.state
        if assessment.accept:z=candidate;current=trial
        row=dict(trial=index,initial_objective=initial,objective=current.objective,profile_status=current.status,
                 z=z.tolist(),physical_scales=current.scales.tolist(),seconds=time.perf_counter()-start,**assessment.to_dict())
        history.append(row);save(checkpoint,dict(z=z.tolist(),state=state.to_dict(),history=history))
        print(f'trial={index} accepted={assessment.accept} loss={current.objective:.8g} rho={assessment.rho} radius={state.radius:g}',flush=True)
    result=dict(initial_objective=initial,final_objective=current.objective,ratio=current.objective/initial,
                accepted=state.accepted,rejected=state.rejected,final_coordinates=z.tolist(),physical_scales=current.scales.tolist(),
                max_constraint_violation=float(max(0.,np.max(abs(z))-2.,-np.min(current.scales))),
                median_trial_seconds=float(np.median([r['seconds'] for r in history])),physics_timing=False)
    save(args.out/'summary.json',result)
    if not current.objective<initial*.01:raise RuntimeError('Synthetic optimizer did not reduce the objective sufficiently')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
