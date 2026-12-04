#!/usr/bin/env python3
"""Independent free Bosted-Christy point values and all represented XML partials.

The four cut controls have local point partials only; moving-cut integrals need
separate qualification. Per-coordinate checkpoints permit immutable resume.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import bosted_christy as r,bosted_christy_xsec as m
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def rows():
    return [[1,z,hit,probe,10.,w,q,1] for z in (0,1) for hit in (2112,2212) for probe in (11,-11)
            for w,q in ((1.1,.3),(1.232,.3),(1.5,.01),(1.7,2.),(2.5,8.))]


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    paths=[GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.cxx',GENIE/'src/Physics/Resonance/XSection/BostedChristyEMPXSec.h',
           ROOT/'reference/bosted_christy_free.cxx',ROOT/'out/reference/bosted-christy-free-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/bosted_christy_free',paths,genie=GENIE,timeout=120,
        native_profile='BostedChristyEMPXSec_Fit_A1_ion_targets_direct_WQ2_density_no_Integral')
    source={p:sha(ROOT/p) for p in ('src/genie_diff_scanner/models/bosted_christy.py','src/genie_diff_scanner/models/bosted_christy_xsec.py','scripts/validate_bosted_christy_free.py')}
    matrix=rows();gates=dict(value_relative=2e-10,xml_scaled_fd=2e-5);fractions=(1.25e-5,3.125e-6)
    signature=digest(dict(source=source,native=native.identity_hash,rows=matrix,gates=gates,fractions=fractions))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,checks=[])
    assert saved['signature']==signature
    with heavy('Bosted free native nominal'):data=native('Fit',matrix,{})
    meta=data[0];parameters={k:jnp.asarray(v) for k,v in (meta['response_parameters']|meta['free_parameters']).items()}
    constants=m.Constants(r.Constants(**meta['constants']),**meta['cross_section_constants'])
    expected=np.asarray([x['value'] for x in data[1:]],float)
    assert np.isfinite(expected).all() and (expected>0).all()
    for row,item in zip(matrix,data[1:]):assert item['actual_a']==1 and item['actual_z']==row[1] and item['valid_process'] and item['valid_kinematics']
    keys=[r.PREFIX+k for k in (*r.RESPONSE_SCALARS,*m.FREE_SCALARS)]
    keys += [r.PREFIX+k+'#'+str(i) for k,n in r.RESPONSE_VECTORS.items() for i in range(n)]
    vector=jnp.array([parameters[k] if '#' not in k else parameters[k.split('#')[0]][int(k.split('#')[1])] for k in keys])
    def unpack(v):
        p={};offset=0
        for name in (*r.RESPONSE_SCALARS,*m.FREE_SCALARS):p[r.PREFIX+name]=v[offset];offset+=1
        for name,n in r.RESPONSE_VECTORS.items():p[r.PREFIX+name]=v[offset:offset+n];offset+=n
        return p
    def fn(v):
        p=unpack(v)
        return jnp.concatenate([m.density(p,10.,jnp.array([row[5] for row in matrix if row[1]==z]),jnp.array([row[6] for row in matrix if row[1]==z]),target_z=z,probe=11,constants=constants).value for z in (0,1)])
    atomic_json(out/'fixture.json',dict(rows=matrix,native=data,keys=keys,source_hashes=source))
    if 'values' not in saved:
        with heavy('Bosted free pure values'):
            values=np.asarray(jax.jit(fn)(vector));error=float(np.max(abs(values-expected)/abs(expected)))
            atomic_json(out/'latest-values.json',dict(values=values.tolist(),native=expected.tolist(),relative=error))
            assert np.isfinite(values).all() and error<gates['value_relative'],error
            saved.update(values=values.tolist(),maximum_relative=error);atomic_json(checkpoint,saved);jax.clear_caches();print('Bosted free40 values passed',error,flush=True)
    if not args.pilot:
        if 'jacobian' not in saved:
            with heavy('Bosted free all146 XML AD'):
                jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector));assert np.isfinite(jac).all()
                saved['jacobian']=jac.tolist();atomic_json(checkpoint,saved);jax.clear_caches();print('Bosted free146 XML AD saved',flush=True)
        jac=np.asarray(saved['jacobian']);pending=[(i,k) for i,k in enumerate(keys) if not any(c['key']==k for c in saved['checks'])]
        for start in range(0,len(pending),8):
            with heavy('Bosted free bounded8-column XML batch '+str(start//8+1)):
                for col,key in pending[start:start+8]:
                    steps=[];parameter=float(vector[col]);pscale=max(abs(parameter),1e-4)
                    for fraction in fractions:
                        step=fraction*pscale;pair=[]
                        for sign in (-1,1):
                            requested=parameter+sign*step;changed=native('Fit',matrix,{key:requested});actual=changed[0]['response_parameters']|changed[0]['free_parameters']
                            actual=actual[key] if '#' not in key else actual[key.split('#')[0]][int(key.split('#')[1])];assert actual==requested
                            pair.append(np.asarray([row['value'] for row in changed[1:]],float))
                        fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,col])*pscale/abs(expected)))
                        latest=dict(step=step,scaled_error=error,native_fd=fd.tolist());atomic_json(out/'latest-fd.json',dict(key=key,result=latest))
                        assert np.isfinite(error) and error<gates['xml_scaled_fd'],(key,error)
                        steps.append(latest)
                    saved['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,col]))));atomic_json(checkpoint,saved);print('Bosted free',key,'both native steps passed',flush=True)
    atomic_json(out/('pilot-summary.json' if args.pilot else 'summary.json'),dict(state='passed',pilot_only=args.pilot,source_hashes=source,
        native_identity_hash=native.identity_hash,values=len(matrix),represented_coordinates=len(keys),qualified_coordinates=len(saved['checks']),
        maximum_relative=saved['maximum_relative'],gates=gates,fractions=fractions,
        scope='Named Fit A=1 ion-target e-/e+ WQ2 density. Four configured cut columns are only locally inactive point derivatives; no moving-cut integral, nuclear smearing, native Integral or Default construction qualification.'))

if __name__=='__main__':main()
