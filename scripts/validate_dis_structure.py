#!/usr/bin/env python3
"""Bounded source/runtime-locked QPM/BY structure-function qualification."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
from genie_diff_scanner.assets.grv98 import load,prepare
from genie_diff_scanner.models import dis_structure as ds
from genie_diff_scanner.core import Target,Current

ROOT=Path(__file__).resolve().parents[1]
GENIE=Path(os.environ.get('GENIE','/Users/pbarham/opt/genie-dev'))


def source_files():
    files=[ROOT/'reference/dis_structure.cxx',ROOT/'reference/catalogue_json.h',ROOT/'out/reference/dis_structure-build-command.json',GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid']
    for name in ['Physics/DeepInelastic/XSection','Physics/PartonDistributions']:
        files += [p for p in (GENIE/'src'/name).rglob('*') if p.suffix in ('.h','.cxx')]
    files += [GENIE/'src'/p for p in ['Framework/Conventions/Constants.h','Framework/Interaction/Target.cxx','Framework/Interaction/Kinematics.cxx','Framework/Interaction/Interaction.cxx',
        'Framework/Algorithm/Algorithm.cxx','Framework/Algorithm/Algorithm.icc','Framework/Algorithm/AlgConfigPool.cxx','Framework/Algorithm/AlgFactory.cxx','Framework/Utils/XmlParserUtils.cxx','Framework/Utils/TuneId.cxx',
        'Framework/Utils/KineUtils.cxx','Framework/Utils/PhysUtils.cxx','Physics/NuclearState/NuclearUtils.cxx','Framework/Numerical/Interpolator2D.cxx']]
    if any(not p.is_file() for p in files):raise ValueError('Missing native source dependency: '+str([str(p) for p in files if not p.is_file()]))
    return files


def parameters(meta,model):
    # Algorithm::GetParam descends through selected subalgorithms if the
    # consumer lacks a local key. Retain consumer identities after resolution.
    def resolve(key,layers):
        for layer in layers:
            if key in meta[layer]:return float(meta[layer][key]['value'])
        raise KeyError(key)
    return dict(structure={k:resolve(k,['registry','pdf_registry','base_pdf_registry']) for k in ds.BASE_KEYS+(ds.BY_KEYS if model=='BY' else ())},
                pdf={k:resolve(k,['pdf_registry','base_pdf_registry']) for k in ds.PDF_KEYS} if meta['pdf_algorithm']=='genie::BYPDF' else {})


def options(meta,model):
    reg=meta['registry'];get=lambda k,default=False:reg[k]['value'] if k in reg else default
    return dict(model=model,pdf_model=meta['pdf_algorithm'].split('::')[-1],include_r=get('IncludeR'),include_nuclear=get('IncludeNuclMod'),
                use2016=get('Use2016Corrections'),charm_off=get('Charm-Prod-Off'),constants=ds.Constants(**meta['constants']))


def predictor(grid,rows,meta,model):
    groups={}
    for i,row in enumerate(rows):
        t,h,p,c,x,q,quark,sea,assume,nonuc,mass=row
        key=(t,h,p,c,quark,sea,assume,nonuc,mass)
        groups.setdefault(key,[]).append((i,x,q))
    compiled=[]
    for key,items in groups.items():
        t,h,p,c,quark,sea,assume,nonuc,mass=key
        target=Target(t,(t//10)%1000,(t//10000)%1000)
        opts=dict(target=target,hit_pdg=h,probe_pdg=p,current=(Current.EM,Current.CC,Current.NC)[c],
                  hit_quark=(quark,bool(sea)) if quark else None,assume_free_nucleon=bool(assume),no_nuclear_correction=bool(nonuc),mass=mass,**options(meta,model))
        # Binding opts as an argument of this factory avoids late-bound closures.
        def build(opts):return jax.jit(jax.vmap(lambda parameters,x,q:ds.structure_functions(grid,parameters,x,q,**opts),in_axes=(None,0,0)))
        compiled.append((jnp.array([a for a,x,q in items]),jnp.array([x for a,x,q in items]),jnp.array([q for a,x,q in items]),build(opts)))
    def predict(p):
        result=jnp.zeros((len(rows),6),dtype=jnp.float64)
        for idx,x,q,fn in compiled:result=result.at[idx].set(fn(p,x,q))
        return result
    return predict


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);native=DirectCampaign(out,ROOT/'out/reference/dis_structure',source_files(),genie=GENIE)
    grid=prepare(load(GENIE/'data/evgen/pdfs/GRV98lo_patched.LHgrid'))
    rows=[]
    for t,h,p,c in [(1000010010,2212,14,1),(1000000010,2112,-14,1),(1000060120,2212,14,2),(1000180400,2112,-14,2),(1000010020,2212,11,0),(1000260560,2112,-11,0)]:
        for x,q in ((.13,.2),(.21,1.7),(.063,11.),(.36,57.)):
            rows.append([t,h,p,c,x,q,0,0,0,0,.938272081 if h==2212 else .939565413])
    summaries=[]
    for model in ('BY','QPM'):
        print('DIS structure baseline: '+model,flush=True)
        raw=native(model,rows);meta=raw[0];p=parameters(meta,model);fn=predictor(grid,rows,meta,model)
        value=np.asarray(fn(p));expected=np.array([r['values'] for r in raw[1:]])
        diff=np.abs(value-expected);scaled=diff/np.maximum(np.abs(expected),1e-12)
        atomic_json(out/(model+'-comparison.json'),dict(rows=rows,meta=meta,parameters=p,native=expected.tolist(),standalone=value.tolist(),max_scaled=float(np.max(scaled))))
        np.testing.assert_allclose(value,expected,rtol=3e-11,atol=3e-13)
        summaries.append(dict(model=model,points=len(rows),maximum_scaled_error=float(np.max(scaled)),native_configs=native.calls))
        atomic_json(out/'progress.json',dict(completed=summaries))
    atomic_json(out/'summary.json',dict(passed=True,scope='bounded initial values only; derivatives/configuration matrix/integrals pending',profiles=summaries,
        source_identity=native.identity_hash,full_P15_complete=False))
    atomic_json(out/'processing-identity.json',{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/genie_diff_scanner/models/dis_structure.py',ROOT/'src/genie_diff_scanner/assets/grv98.py',ROOT/'scripts/direct_native_campaign.py']})
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':
    print('Waiting for DIS structure compute slot',flush=True)
    with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);main()
