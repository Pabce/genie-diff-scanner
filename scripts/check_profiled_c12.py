#!/usr/bin/env python3
"""Bounded real C12 unit-scale/profile recombination and shape-derivative check."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from run_all_xml_fit import Evaluator,load_assets
from genie_diff_scanner.observables import c12
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from genie_diff_scanner.inference.profiled_c12 import ProfiledEvaluator
from genie_diff_scanner.parameters import g21
from benchmark_xml_fit import save,digest
from validation_progress import progress


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','preparation','out'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--points',default='50,120,249');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    base=json.loads((args.fit/'identity.json').read_text());z=np.array(json.loads((args.fit/'history.json').read_text())[-1]['z'])
    data,model,assets=load_assets(args.preparation);indices=list(map(int,args.points.split(',')));data=data[indices]
    bound=FitSpec.from_dict(base['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));guard=NativeKNOConstraints(bound)
    identity=dict(input_fit=digest(args.fit/'identity.json'),parameters=z.tolist(),points=indices,
                  driver=digest(__file__),rules=base['rules'],join_strides=base['join_strides'],assets=assets,
                  source={str(p):digest(p) for p in (Path(__file__).resolve().parents[1]/'src').rglob('*.py')})
    ip=args.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Challenge identity changed')
    save(ip,identity)
    evaluator=Evaluator(data,model,bound,args.out,base['rules'],workers=1,join_strides=base['join_strides'],
                        fold_options=dict(derivative_mode='fused',angular_mode='factored'))
    p=ProfiledEvaluator(evaluator)
    with progress('Real C12 profile/unit recombination challenge'):
        loss,g,values,jac=p.objective(z);fitted=p.last_z.copy();solution=p.last_solution;outer_jac=p.last_outer_jacobian
        save(args.out/'profile.json',p.receipt)
        if not guard.check(fitted)['passed']:raise RuntimeError('Profiled point violated GENIE constraints')
        rawloss,rawg,rawv,rawj=evaluator.objective(fitted)
        errors=data['error_random_nb_sr_GeV'];dv=float(np.max(abs(values-rawv)/errors[:,None]));dg=float(np.max(abs(jac-rawj)/errors[:,None,None]))
        record=dict(points=indices,profile_status=solution.status,physical_scales=solution.scales.tolist(),
                    loss=loss,direct_loss=rawloss,max_component_value_error=dv,max_full36_jacobian_error=dg,
                    passed=bool(dv<1e-9 and dg<1e-9),native_constraints=guard.check(fitted))
        save(args.out/'recombination.json',record);print('Full36 recombination',record,flush=True)
        if not record['passed']:raise RuntimeError('Full-model recombination failed')
        records=[]
        if outer_jac is not None:
            for name in ('RES-Mv','RFG-NucRemovalE@Pdg=1000060120'):
                k=bound.names.index(g21.resolve(name).canonical);column=int(np.flatnonzero(p.outer_indices==k)[0]);h=1e-5
                plus=z.copy();minus=z.copy();plus[k]+=h;minus[k]-=h
                if not guard.check(plus)['passed'] or not guard.check(minus)['passed']:raise RuntimeError('Infeasible finite difference')
                p.objective(plus,False);rp=p.last_solution.residual.copy();sp=p.last_solution.status
                p.objective(minus,False);rm=p.last_solution.residual.copy();sm=p.last_solution.status
                error=float(np.max(abs((rp-rm)/(2*h)-outer_jac[:,column])))
                item=dict(name=name,max_profile_derivative_error=error,branches=[sp,sm],passed=bool(error<.002 and sp==sm==solution.status))
                records.append(item);save(args.out/'profile-fd.json',records);print('Profile FD',item,flush=True)
            if not all(r['passed'] for r in records):raise RuntimeError('Profile derivative check failed')
        else:save(args.out/'profile-fd.json',dict(status='not_available',reason=solution.status))


if __name__=='__main__':main()
