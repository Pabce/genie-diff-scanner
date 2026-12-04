#!/usr/bin/env python3
"""Checkpointed reordered-DIS value, all-column FD and direct-reference checks."""
import argparse,hashlib,json,time
from pathlib import Path
import jax
import numpy as np
from run_all_xml_fit import load_assets,ROOT
from genie_diff_scanner.observables import c12
from genie_diff_scanner.observables.dis_x_c12 import DisXFold,Rules
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.native_kno import NativeKNOConstraints
from genie_diff_scanner.inference.smooth_branches import SmoothBranches
from check_all_xml_gradients import feasible_difference
from benchmark_xml_fit import digest,save
from validation_progress import progress

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','preparation','out'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--points',default='50,120,249');ap.add_argument('--step',type=int,default=10)
    ap.add_argument('--rule',default='4,2,4,16,16,8');ap.add_argument('--chunk',type=int,default=32)
    ap.add_argument('--skip-fd',action='store_true');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    source=json.loads((a.fit/'identity.json').read_text());entry=next(x for x in json.loads((a.fit/'history.json').read_text()) if x['step']==a.step);z=np.asarray(entry['z'])
    knobs=list(map(int,a.rule.split(',')));rule=Rules(*knobs)
    identity=dict(fit=digest(a.fit/'identity.json'),parameters=z.tolist(),rule=rule.__dict__,points=list(map(int,a.points.split(','))),chunk=a.chunk,sources={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'src').rglob('*.py')},driver=digest(__file__))
    ip=a.out/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Validation identity changed')
    save(ip,identity);data,model,_=load_assets(a.preparation)
    bound=FitSpec.from_dict(source['spec']).bind(c12.replace(c12.Parameters(),'PDF-Q2min',.80001));guard=NativeKNOConstraints(bound)
    points=np.stack([data['E_GeV'],data['E_GeV']-data['omega_GeV'],np.cos(np.deg2rad(data['theta_deg']))],axis=1)
    branches=SmoothBranches(bound,model,points);branches.select(z);fold=DisXFold(model,bound,rule,x_chunk=a.chunk)
    jax.config.update('jax_compilation_cache_dir',str(a.out/'jax-cache'))
    cache=a.out/'evaluations';cache.mkdir(exist_ok=True)
    def evaluate(zz,gradient):
        key=hashlib.sha256(np.asarray(zz,dtype='<f8').tobytes()).hexdigest();path=cache/(key+('.ad.npz' if gradient else '.npz'))
        if path.exists():
            with np.load(path) as record:
                if not np.array_equal(record['z'],zz):raise ValueError('Parameter hash collision')
                return record['value'],record['jacobian']
        shared=fold.shared_factory.prepare(zz,gradient);values=[];jac=[]
        for i in identity['points']:
            v,g,_=fold.evaluate(zz,points[i],gradient,shared);values.append(v[1]);jac.append(g[1])
        values=np.asarray(values);jac=np.asarray(jac);np.savez(path,z=zz,value=values,jacobian=jac)
        return values,jac
    with progress('DIS-x direct comparison and finite differences'):
        v,g=evaluate(z,True);oldv=[];oldg=[];key=hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()
        for i in identity['points']:
            with np.load(a.fit/'evaluations'/'fine'/key/f'point-{i:03d}.npz') as reference:oldv.append(reference['value'][1]);oldg.append(reference['jacobian'][1])
        sigma=data['error_random_nb_sr_GeV'][identity['points']]*2*np.pi
        dv=abs(v-oldv)/sigma;dg=abs(g-np.array(oldg))/sigma[:,None]
        parity=dict(max_value_sigma=float(dv.max()),max_gradient_sigma=float(dg.max()),passed=bool(np.isfinite(v).all() and np.isfinite(g).all() and dv.max()<.02 and dg.max()<.02))
        save(a.out/'direct-comparison.json',parity);print('Direct comparison',parity,flush=True)
        if not parity['passed']:raise RuntimeError('DIS-x direct comparison failed')
        if not a.skip_fd:
            out=a.out/'finite-differences.json';records=json.loads(out.read_text())['columns'] if out.exists() else []
            for k,c in enumerate(bound.spec.free):
                if any(x['name']==c.name for x in records):continue
                step=branches.fd_step(k,1e-5)
                fn=lambda zz:evaluate(zz,False)[0] if guard.check(zz)['passed'] and branches.contains(zz) else np.nan
                fd,stencil=feasible_difference(fn,z,k,step);error=abs(fd-g[:,k])/sigma
                row=dict(name=c.name,step=step,stencil=stencil,max_error_sigma=float(np.max(error)),passed=bool(np.isfinite(error).all() and error.max()<.002))
                records.append(row);save(out,dict(columns=records,passed=len(records)==len(z) and all(r['passed'] for r in records)));print('FD',row,flush=True)
            if not all(x['passed'] for x in records):raise RuntimeError('DIS-x finite differences failed')

if __name__=='__main__':main()
