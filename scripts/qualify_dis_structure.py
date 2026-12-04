#!/usr/bin/env python3
"""Two-step native XML derivatives and discrete QPM/BY structure profiles."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from validate_dis_structure import ROOT,GENIE,source_files,parameters,predictor
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.assets.grv98 import load,prepare


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    native=DirectCampaign(out,ROOT/'out/reference/dis_structure',source_files(),genie=GENIE)
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
    pilot=json.loads((ROOT/'audit/full-port-execution-2026-10-31/dis-general/structure-pilot-v2/BY-comparison.json').read_text())
    rows=pilot['rows'];completed=[]
    profiles=[('BY-structure-cutoff','BY',{'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86},None),
              ('BY-pdf-cutoff','BY',{'sf:PDF-Q2min':.86,'pdf:PDF-Q2min':.91},[('structure','PDF-Q2min'),('pdf','PDF-Q2min')]),
              ('QPM','QPM',{'sf:PDF-Q2min':.91},None)]
    for label,model,overrides,only in profiles:
        print('Qualifying DIS XML profile '+label,flush=True)
        native_rows=native(model,rows,overrides);meta=native_rows[0];p=parameters(meta,model);fn=predictor(grid,rows,meta,model)
        vector,unravel=ravel_pytree(p);flat=lambda v:fn(unravel(v));value=np.asarray(flat(vector));reference=np.array([r['values'] for r in native_rows[1:]])
        np.testing.assert_allclose(value,reference,rtol=3e-11,atol=3e-13)
        print('Computing complete DIS structure Jacobian for '+label,flush=True)
        jac=np.asarray(jax.jacfwd(flat)(vector));keys=[(consumer,key) for consumer in sorted(p) for key in sorted(p[consumer])]
        checks=[]
        for col,(consumer,key) in enumerate(keys):
            if only is not None and (consumer,key) not in only:continue
            origin=float(p[consumer][key]);prefix='sf' if consumer=='structure' else 'pdf'
            for fraction in (5e-5,1.25e-5):
                step=fraction*max(abs(origin),.1);pair=[]
                for sign in (-1,1):
                    changed=dict(overrides);changed[prefix+':'+key]=origin+sign*step
                    raw=native(model,rows,changed);resolved=parameters(raw[0],model)
                    expected=np.array([r['values'] for r in raw[1:]])
                    np.testing.assert_allclose(fn(resolved),expected,rtol=3e-11,atol=3e-13)
                    # Explicit parent cutoff overrides isolate consumer coordinates.
                    for c in p:
                        for k in p[c]:
                            target=origin+sign*step if (c,k)==(consumer,key) else p[c][k]
                            if resolved[c][k]!=target:raise ValueError('Unexpected inherited parameter mutation: '+c+':'+k)
                    pair.append(expected)
                fd=(pair[1]-pair[0])/(2*step);scale=max(abs(origin),.1)
                error=float(np.max(np.abs(fd-jac[:,:,col])*scale/np.maximum(np.abs(reference),1e-8)))
                record=dict(consumer=consumer,key=key,step=step,max_scaled_error=error,maximum_absolute_derivative=float(np.max(abs(jac[:,:,col]))))
                checks.append(record);atomic_json(out/(label+'-progress.json'),dict(checks=checks))
                if error>3e-5:raise AssertionError('Native FD gate failed: '+json.dumps(record))
            print(f'DIS XML {label}: {consumer}:{key} passed both steps',flush=True)
        direction=jnp.linspace(.01,.02,len(vector));cotangent=jnp.ones(value.shape)
        _,jvp=jax.jvp(flat,(vector,),(direction,));_,pull=jax.vjp(flat,vector)
        np.testing.assert_allclose(jnp.vdot(jvp,cotangent),jnp.vdot(direction,pull(cotangent)[0]),rtol=3e-12,atol=1e-10)
        item=dict(label=label,model=model,overrides=overrides,checks=checks,keys=keys,points=len(rows),passed=True)
        atomic_json(out/(label+'-summary.json'),item);completed.append(item)
    # Distinct native switches and selected PDF dependencies, with exact masks.
    switches=[{}, {'sf:IncludeR':False},{'sf:IncludeNuclMod':False},{'sf:Use2016Corrections':True},{'sf:Charm-Prod-Off':True},
              {'sf:IncludeR':False,'sf:IncludeNuclMod':False,'sf:Use2016Corrections':True,'sf:Charm-Prod-Off':True}]
    discrete=[]
    for model in ('BY','QPM'):
        for change in switches+[{'sf:PDF-Set':'GRV98LO' if model=='BY' else 'BYPDF'}]:
            raw=native(model,rows,change);p=parameters(raw[0],model);fn=predictor(grid,rows,raw[0],model)
            actual=np.asarray(fn(p));expected=np.array([r['values'] for r in raw[1:]])
            np.testing.assert_allclose(actual,expected,rtol=3e-11,atol=3e-13)
            discrete.append(dict(model=model,overrides=change,points=len(rows),max_absolute_error=float(np.max(abs(actual-expected)))))
            atomic_json(out/'discrete-progress.json',discrete)
            print('DIS selector passed: '+model+' '+str(change),flush=True)
    atomic_json(out/'summary.json',dict(passed=True,profiles=completed,discrete_profiles=discrete,identity_hash=native.identity_hash,
        derivative_budget=3e-5,value_rtol=3e-11,value_atol=3e-13,full_P15_complete=False,
        caveats=['Structure functions only; cross-section/charm-subtraction/integral layers pending','Default0.8 cutoff at native GRV clamp is a nonsmooth domain, not a two-sided derivative fixture','Consumer cutoff coordinates explicitly separated for derivative checks']))
    paths=[Path(__file__),ROOT/'scripts/validate_dis_structure.py',ROOT/'scripts/direct_native_campaign.py',ROOT/'src/genie_diff_scanner/models/dis_structure.py',ROOT/'src/genie_diff_scanner/models/dis_em.py',ROOT/'src/genie_diff_scanner/assets/grv98.py']
    atomic_json(out/'processing-identity.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
    print('DIS structure XML/configuration qualification complete',flush=True)


if __name__=='__main__':
    print('Waiting for DIS structure XML qualification compute slot',flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
