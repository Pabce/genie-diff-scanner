#!/usr/bin/env python3
"""Bounded native Bosted-Christy response dependencies and all XML partials."""
import argparse,json,shutil
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as bc
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def responses(parameters,constants,w,q):
    return jnp.stack([f(parameters,q,w,constants=constants,polarization=sf,is_deuterium=d)
        for f in (bc.sigma_resonance,bc.sigma_nonresonance) for sf,d in ((0,False),(1,False),(0,True))],axis=-1)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--seed-native',type=Path,help='Reuse verified matching immutable native vectors only')
    ap.add_argument('--seed-processing',type=Path,help='Reuse verified unchanged-production values/AD from the preserved coarse-stencil campaign')
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    paths=[GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',
           ROOT/'reference/bosted_christy.cxx',ROOT/'out/reference/bosted-christy-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/bosted_christy',paths,genie=GENIE,timeout=120,
        native_profile='BostedChristyEMPXSec_Fit_resolved_response_helpers_only_no_Integral')
    if args.seed_native:
        seed=args.seed_native.resolve()
        assert digest(json.loads((seed/'identity.json').read_text()))==native.identity_hash
        for path in (seed/'cache').iterdir():
            target=out/'cache'/path.name
            if path.is_file():
                if target.exists():assert sha(target)==sha(path)
                else:shutil.copy2(path,target)
            elif path.is_dir():shutil.copytree(path,target,dirs_exist_ok=True)
        atomic_json(out/'native-reuse.json',dict(source=str(seed),identity=native.identity_hash,processing_values_reused=False))
    source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','scripts/validate_bosted_christy.py')}
    rows=[[1,1,2212,11,10.,w,q,0] for w in (1.1,1.232,1.5,1.7,2.5) for q in (.01,.3,2.,8.)]
    gates=dict(value_scaled=2e-11,xml_scaled_fd=2e-5)
    fd_fractions=(1.25e-5,3.125e-6)
    signature=digest(dict(source=source,native=native.identity_hash,rows=rows,gates=gates,fd_fractions=fd_fractions))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,checks=[])
    assert saved['signature']==signature
    if args.seed_processing and not checkpoint.exists():
        seed=args.seed_processing.resolve();oldfixture=json.loads((seed/'fixture.json').read_text())
        oldsource=oldfixture['source_hashes'];own='scripts/validate_bosted_christy.py'
        assert {k:v for k,v in source.items() if k!=own}=={k:v for k,v in oldsource.items() if k!=own}
        assert sha(seed/'validate-before-mass-stencil.py')==oldsource[own]
        assert digest(json.loads((seed/'identity.json').read_text()))==native.identity_hash
        assert oldfixture['rows']==rows
        old=json.loads((seed/'progress.json').read_text())
        assert old['signature']==digest(dict(source=oldsource,native=native.identity_hash,rows=rows,gates=gates))
        assert not old['checks']
        saved.update(values=old['values'],value_scaled=old['value_scaled'],jacobian=old['jacobian'])
        assert np.asarray(saved['jacobian']).shape==(20,6,141) and np.isfinite(saved['jacobian']).all()
        atomic_json(out/'processing-source-bridge.json',dict(passed=True,production_unchanged=True,
            old_source=oldsource,new_source=source,saved_checkpoint_sha256=sha(seed/'progress.json'),
            reused_values=120,reused_jacobian_coordinates=141,old_fractions=[2e-4,5e-5],new_fractions=fd_fractions,
            diagnostic='../response-mass-stencil-v1/result.json',gate_unchanged=gates['xml_scaled_fd']))
        atomic_json(checkpoint,saved)
    with heavy('Bosted-Christy response native nominal'):data=native('Fit',rows,{})
    meta=data[0];parameters={k:jnp.asarray(v) for k,v in meta['response_parameters'].items()};constants=bc.Constants(**meta['constants'])
    expected=np.asarray([r['responses'] for r in data[1:]]);assert np.isfinite(expected).all()
    ws=jnp.asarray([r[5] for r in rows]);qs=jnp.asarray([r[6] for r in rows])
    keys=[bc.PREFIX+k for k in bc.RESPONSE_SCALARS]
    keys += [bc.PREFIX+k+'#'+str(i) for k,n in bc.RESPONSE_VECTORS.items() for i in range(n)]
    def pack(p):return jnp.array([p[k] if '#' not in k else p[k.split('#')[0]][int(k.split('#')[1])] for k in keys])
    vector=pack(parameters)
    def unpack(v):
        p={};offset=0
        for name in bc.RESPONSE_SCALARS:p[bc.PREFIX+name]=v[offset];offset+=1
        for name,n in bc.RESPONSE_VECTORS.items():p[bc.PREFIX+name]=v[offset:offset+n];offset+=n
        return p
    fn=lambda v:responses(unpack(v),constants,ws,qs)
    atomic_json(out/'fixture.json',dict(rows=rows,native=data,keys=keys,source_hashes=source))
    scale=np.maximum(np.max(abs(expected),axis=1,keepdims=True),1e-20)
    if 'values' not in saved:
        with heavy('Bosted-Christy response pure values'):
            values=np.asarray(jax.jit(fn)(vector));error=float(np.max(abs(values-expected)/scale))
            atomic_json(out/'latest-values.json',dict(values=values.tolist(),native=expected.tolist(),scaled_error=error))
            assert np.isfinite(values).all() and error<gates['value_scaled'],error
            saved.update(values=values.tolist(),value_scaled=error);atomic_json(checkpoint,saved);jax.clear_caches()
            print('Bosted-Christy responses',len(rows)*6,'values passed',error,flush=True)
    if not args.pilot:
        if 'jacobian' not in saved:
            with heavy('Bosted-Christy response all XML AD'):
                jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector));assert np.isfinite(jac).all()
                saved['jacobian']=jac.tolist();atomic_json(checkpoint,saved);jax.clear_caches()
                print('Bosted-Christy all',len(keys),'response XML columns saved',flush=True)
        jac=np.asarray(saved['jacobian'])
        pending=[(col,key) for col,key in enumerate(keys) if not any(c['key']==key for c in saved['checks'])]
        for start in range(0,len(pending),4):
            group=pending[start:start+4]
            with heavy(f'Bosted-Christy XML bounded4-column batch {start//4+1}/{(len(pending)+3)//4}'):
                for col,key in group:
                    steps=[];parameter=float(vector[col]);pscale=max(abs(parameter),1e-4)
                    for fraction in fd_fractions:
                        step=fraction*pscale;pair=[]
                        for sign in (-1,1):
                            requested=parameter+sign*step;changed=native('Fit',rows,{key:requested})
                            actual=changed[0]['response_parameters']
                            actual=actual[key] if '#' not in key else actual[key.split('#')[0]][int(key.split('#')[1])]
                            assert actual==requested,(key,actual,requested)
                            pair.append(np.asarray([r['responses'] for r in changed[1:]]))
                        fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,:,col])*pscale/scale))
                        latest=dict(step=step,scaled_error=error,native_fd=fd.tolist());atomic_json(out/'latest-fd.json',dict(key=key,result=latest))
                        assert np.isfinite(error) and error<gates['xml_scaled_fd'],(key,error)
                        steps.append(latest)
                    saved['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,:,col]))));atomic_json(checkpoint,saved)
                    print('Bosted-Christy',key,'both native steps passed',flush=True)
    atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'),dict(state='passed',pilot_only=args.pilot,source_hashes=source,
        native_identity_hash=native.identity_hash,values=len(rows)*6,represented_coordinates=len(keys),qualified_coordinates=len(saved['checks']),
        maximum_scaled_value=saved['value_scaled'],gates=gates,fd_fractions=fd_fractions,
        maximum_scaled_native_fd=max((s['scaled_error'] for c in saved['checks'] for s in c['steps']),default=None),
        scope='Named Fit proton/deuterium transverse/longitudinal response helpers only. No differential XSec/nuclear-smearing/integral/default-construction qualification.'))

if __name__=='__main__':main()
