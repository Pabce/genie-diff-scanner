#!/usr/bin/env python3
"""Native shared-BYPDF consumer alias derivatives in full QPM DIS."""
import argparse,fcntl,time
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from validate_dis_general import ROOT,GENIE,source_files,parameters,predictor,pilot_rows
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.models.dis_structure import PDF_KEYS


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),ROOT/'scripts/validate_dis_general.py',ROOT/'src/genie_diff_scanner/models/dis_general.py',ROOT/'src/genie_diff_scanner/models/charm_dis.py',ROOT/'src/genie_diff_scanner/models/dis_structure.py']
    identity={str(p.relative_to(ROOT)):sha(p) for p in sources}
    native=DirectCampaign(out,ROOT/'out/reference/dis_general',source_files(),genie=GENIE);grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
    rows=pilot_rows('QPM')+[[1000060120,2212,14,1,100.,.003,.7,0,0,0,0,.938272081],[1000180400,2112,-14,1,100.,.004,.4,0,0,0,0,.939565413]]
    overrides={'charm:PDF-Set':'BYPDF','sf:PDF-Q2min':.86,'pdf:PDF-Q2min':.91};raw=native('QPM',rows,overrides);p=parameters(raw[0],'QPM')
    assert p['pdf']==p['charm_pdf'];fn=predictor(grid,rows,raw,'QPM');vector=jnp.asarray([p['pdf'][k] for k in PDF_KEYS])
    def linked(v):
        pp={c:dict(values) for c,values in p.items()};shared=dict(zip(PDF_KEYS,v));pp['pdf']=shared;pp['charm_pdf']=shared;return fn(pp)
    value=np.array([r['value'] for r in raw[1:]]);np.testing.assert_allclose(linked(vector),value,rtol=5e-10,atol=1e-28)
    jac=np.asarray(jax.jacfwd(linked)(vector));checks=[]
    for col,key in enumerate(PDF_KEYS):
        origin=p['pdf'][key]
        for fraction in (5e-5,1.25e-5):
            step=fraction*max(abs(origin),.1);pair=[]
            for sign in (-1,1):
                v=origin+sign*step;rr=native('QPM',rows,{**overrides,'pdf:'+key:v});pp=parameters(rr[0],'QPM')
                for c in p:
                    for k in p[c]:assert pp[c][k]==(v if c in ('pdf','charm_pdf') and k==key else p[c][k])
                reference=np.array([r['value'] for r in rr[1:]]);np.testing.assert_allclose(linked(vector.at[col].set(v)),reference,rtol=5e-10,atol=1e-28);pair.append(reference)
            fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,col])*max(abs(origin),.1)/np.maximum(abs(value),1e-20)))
            checks.append(dict(key=key,step=step,max_scaled_error=error));atomic_json(out/'progress.json',checks);assert error<3e-5
        print('Shared SF/charm BYPDF '+key+' passed both native steps',flush=True)
    assert identity=={str(p.relative_to(ROOT)):sha(p) for p in sources}
    atomic_json(out/'summary.json',dict(passed=True,rows=rows,overrides=overrides,parameters=p,checks=checks,native=value.tolist(),sources=identity,native_identity=native.identity_hash,source_alias='The selected native BYPDF/Default factory instance supplies both the SF and charm PDF consumers; each of its four XML controls changes both occurrences.'))

if __name__=='__main__':
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        print('DIS shared PDF check waiting for slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
