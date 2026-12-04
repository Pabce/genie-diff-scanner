#!/usr/bin/env python3
"""Fresh-native XML derivatives for QPM DIS and Aivazis charm densities."""
import argparse,fcntl,json,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
from validate_dis_general import ROOT,GENIE,source_files,parameters,predictor,pilot_rows,phase_check
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.assets.grv98 import load,prepare


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);native=DirectCampaign(out,ROOT/'out/reference/dis_general',source_files(),genie=GENIE)
    paths=[Path(__file__),ROOT/'scripts/validate_dis_general.py',ROOT/'src/genie_diff_scanner/models/dis_general.py',ROOT/'src/genie_diff_scanner/models/charm_dis.py',ROOT/'src/genie_diff_scanner/models/inelastic_phase_space.py',ROOT/'src/genie_diff_scanner/models/dis_structure.py']
    processing={str(p.relative_to(ROOT)):sha(p) for p in paths}
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'));summaries=[]
    profiles=[('CHARM-GRV','CHARM',{}),('CHARM-BYPDF','CHARM',{'charm:PDF-Set':'BYPDF','pdf:PDF-Q2min':.91}),
        ('QPM-BY','QPM',{'sf:PDF-Q2min':.91,'pdf:PDF-Q2min':.86})]
    for label,model,overrides in profiles:
        rows=pilot_rows(model)
        # Low-Q² yet high-W charm points exercise the selected PDF floor.
        rows += [[1000060120,2212,14,1,100.,.003,.7,0,0,0,0,.938272081],
                 [1000180400,2112,-14,1,100.,.004,.4,0,0,0,0,.939565413]]
        raw=native(model,rows,overrides);p=parameters(raw[0],model);fn=predictor(grid,rows,raw,model)
        vector,unravel=ravel_pytree(p);flat=lambda v:fn(unravel(v));value=np.asarray(flat(vector));expected=np.array([r['value'] for r in raw[1:]])
        np.testing.assert_allclose(value,expected,rtol=5e-10,atol=1e-28)
        print('Computing complete density Jacobian '+label,flush=True)
        jac=np.asarray(jax.jacfwd(flat)(vector));assert np.isfinite(jac).all()
        keys=[(c,k) for c in sorted(p) for k in sorted(p[c])];checks=[]
        for col,(consumer,key) in enumerate(keys):
            prefix={'xsec':'top','structure':'sf','pdf':'pdf','charm':'charm'}[consumer]
            origin=p[consumer][key]
            for fraction in (5e-5,1.25e-5):
                step=fraction*max(abs(origin),.1);pair=[]
                for sign in (-1,1):
                    change=dict(overrides);change[prefix+':'+key]=origin+sign*step
                    perturbed=native(model,rows,change);resolved=parameters(perturbed[0],model);prediction=np.asarray(fn(resolved));reference=np.array([r['value'] for r in perturbed[1:]])
                    np.testing.assert_allclose(prediction,reference,rtol=5e-10,atol=1e-28)
                    for c in p:
                        for k in p[c]:
                            target=origin+sign*step if (c,k)==(consumer,key) else p[c][k]
                            if resolved[c][k]!=target:raise AssertionError(('Unexpected consumer mutation',c,k,resolved[c][k],target))
                    pair.append(reference)
                fd=(pair[1]-pair[0])/(2*step)
                scaled=np.abs(fd-jac[:,col])*max(abs(origin),.1)/np.maximum(abs(expected),1e-20)
                record=dict(consumer=consumer,key=key,step=step,max_scaled_error=float(max(scaled)),max_absolute_jacobian=float(max(abs(jac[:,col]))))
                checks.append(record);atomic_json(out/(label+'-progress.json'),checks)
                if record['max_scaled_error']>3e-5:raise AssertionError(('Native density FD gate',record))
            print(label+' XML '+consumer+':'+key+' passed both steps',flush=True)
        tangent=jnp.linspace(.01,.02,len(vector));cot=jnp.linspace(.1,1.,len(rows));_,jvp=jax.jvp(flat,(vector,),(tangent,));_,pull=jax.vjp(flat,vector)
        np.testing.assert_allclose(jnp.vdot(jvp,cot),jnp.vdot(tangent,pull(cot)[0]),rtol=5e-12,atol=1e-26)
        item=dict(label=label,model=model,overrides=overrides,rows=rows,parameters=p,checks=checks,coordinate_keys=keys,native=expected.tolist(),standalone=value.tolist(),passed=True)
        atomic_json(out/(label+'-summary.json'),item);summaries.append(dict(label=label,points=len(rows),coordinate_count=len(keys),maximum_scaled_derivative_error=max(c['max_scaled_error'] for c in checks)))
    discrete=[]
    rows=pilot_rows('QPM')
    for model,overrides in [('QPM',{'top:SFAlg':'QPMDISStrucFunc'}),('QPM',{'top:DIS-CC-XSecScale':1.4,'top:DIS-NC-XSecScale':2.3,'top:DIS-EM-XSecScale':.7}),('QPM',{'sf:Charm-Prod-Off':True}),('QPM',{'sf:Use2016Corrections':True}),('QPM',{'sf:PDF-Set':'GRV98LO'}),('QPM',{'charm:PDF-Set':'BYPDF'})]:
        changed_rows=[]
        for row in rows:
            changed_rows.append(row)
            for assume,nonuc in ((1,0),(0,1),(1,1)):
                copy=list(row);copy[9:11]=[assume,nonuc];changed_rows.append(copy)
        raw=native(model,changed_rows,overrides);p=parameters(raw[0],model);actual=np.asarray(predictor(grid,changed_rows,raw,model)(p));expected=np.array([r['value'] for r in raw[1:]])
        np.testing.assert_allclose(actual,expected,rtol=5e-10,atol=1e-28)
        item=dict(model=model,overrides=overrides,points=len(changed_rows),max_scaled_error=float(max(abs(actual-expected)/np.maximum(abs(expected),1e-25))))
        discrete.append(item);atomic_json(out/'discrete-progress.json',discrete);print('DIS density switches passed '+str(overrides),flush=True)
    if processing!={str(p.relative_to(ROOT)):sha(p) for p in paths}:raise RuntimeError('Processing source changed during campaign; preserve native results and replay')
    atomic_json(out/'summary.json',dict(passed=True,profiles=summaries,discrete_profiles=discrete,native_identity=native.identity_hash,native_new=native.calls,native_cached=native.cached,
        sources=processing,scope='Differential XML and selector profiles only; finite integrals/nuclear fold/general tune closure pending'))
    print('DIS/charm density XML qualification complete',flush=True)

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('DIS/charm XML waiting for shared slot',flush=True);time.sleep(15)
        main()
