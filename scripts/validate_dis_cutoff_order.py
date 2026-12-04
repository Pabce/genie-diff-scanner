#!/usr/bin/env python3
"""QPM cross-section native checks with the child PDF floor above the SF floor."""
import argparse,fcntl,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import numpy as np
from validate_dis_general import ROOT,GENIE,source_files,parameters,predictor,pilot_rows
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.inventory.native import atomic_json


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),ROOT/'scripts/validate_dis_general.py',ROOT/'src/genie_diff_scanner/models/dis_general.py',ROOT/'src/genie_diff_scanner/models/charm_dis.py',ROOT/'src/genie_diff_scanner/models/dis_structure.py']
    identity={str(p.relative_to(ROOT)):sha(p) for p in files}
    native=DirectCampaign(out,ROOT/'out/reference/dis_general',source_files(),genie=GENIE);grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
    rows=pilot_rows('QPM');overrides={'sf:PDF-Q2min':.86,'pdf:PDF-Q2min':.91};raw=native('QPM',rows,overrides)
    p=parameters(raw[0],'QPM');fn=predictor(grid,rows,raw,'QPM');reference=np.array([r['value'] for r in raw[1:]])
    np.testing.assert_allclose(fn(p),reference,rtol=5e-10,atol=1e-28)
    checks=[]
    for consumer,prefix in (('structure','sf'),('pdf','pdf')):
        origin=p[consumer]['PDF-Q2min']
        def changed(value):
            pp={k:dict(v) for k,v in p.items()};pp[consumer]['PDF-Q2min']=value;return fn(pp)
        ad=np.asarray(jax.jacfwd(changed)(origin))
        if consumer=='structure':np.testing.assert_array_equal(ad,np.zeros_like(ad))
        else:assert np.max(abs(ad))>0
        for fraction in (5e-5,1.25e-5):
            step=fraction*max(abs(origin),.1);pair=[]
            for sign in (-1,1):
                perturbation=origin+sign*step;override={**overrides,prefix+':PDF-Q2min':perturbation};rr=native('QPM',rows,override);pp=parameters(rr[0],'QPM')
                for c in p:
                    for key in p[c]:assert pp[c][key]==(perturbation if (c,key)==(consumer,'PDF-Q2min') else p[c][key])
                expected=np.array([r['value'] for r in rr[1:]]);np.testing.assert_allclose(changed(perturbation),expected,rtol=5e-10,atol=1e-28);pair.append(expected)
            fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-ad)*max(abs(origin),.1)/np.maximum(abs(reference),1e-20)))
            checks.append(dict(consumer=consumer,key='PDF-Q2min',step=step,max_scaled_error=error));atomic_json(out/'progress.json',checks)
            assert error<3e-5
        print('QPM child-cutoff profile '+consumer+' passed both native steps',flush=True)
    assert identity=={str(p.relative_to(ROOT)):sha(p) for p in files}
    atomic_json(out/'summary.json',dict(passed=True,rows=rows,overrides=overrides,checks=checks,parameters=p,native=reference.tolist(),sources=identity,native_identity=native.identity_hash))

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:print('DIS child-cutoff check waiting for slot',flush=True);time.sleep(1)
        main()
