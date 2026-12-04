#!/usr/bin/env python3
"""Direct native XML checks of explicit stationary nuclear RES densities.

Named RS/BRS/MK WithPauliBlock profiles, SuSA table, no nuclear convolution.
Immutable native vectors and group/coordinate checkpoints permit resumption.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_nuclear as n,res_nuclear_xsec as full,res_weak as rs,res_bskln as bs
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from validate_res_nuclear import source_closure as factor_closure,GENIE
from validate_res_nuclear_xsec import ROOT,sources
from validate_res_mk import inputs as mk_inputs
from validate_res_bskln import inputs as bs_inputs
from res_mk_validation_lock import heavy


def source_closure():
    return factor_closure()+[ROOT/'reference/res_nuclear_xsec.cxx',ROOT/'out/reference/res-nuclear-xsec-build-command.json']


def groups(family):
    result=[]
    if family=='MK':
        for channel,probe,hit,current in ((2,14,2112,0),(4,14,2212,1),(9,-14,2212,0),(13,-14,2112,1)):
            for dim in (3,4):
                a,z=(12,6) if probe>0 else (40,18)
                rows=[[a,z,hit,probe,current,channel,5.,w,q,ct,phi,dim,0]
                      for w,q,ct,phi in ((1.2,.1,-.7,.4),(1.45,.3,.2,1.3),(1.55,.8,-.3,4.1))]
                result.append(rows)
    else:
        for resonance in (0,1,8):
            for probe,hit,current in ((14,2112,0),(-14,2212,0),(14,2212,1),(-14,2112,1)):
                a,z=(12,6) if probe>0 else (40,18)
                result.append([[a,z,hit,probe,current,resonance,5.,w,q,.2,.7,2,0]
                               for w,q in ((1.2,.02),(1.2,.2),(1.55,.8))])
    return result


def inputs(family,meta):
    if family=='MK':
        p,c,branching=mk_inputs(meta)
        return p,c,dict(branching=branching)
    p,c,counts=bs_inputs(meta,bs.Profile()) if family=='BSKLN' else (None,None,None)
    if family=='RS':
        defaults={'MaxNWidthForN0Res':6.,'MaxNWidthForGNRes':4.,'MaxNWidthForN2Res':2.}
        p={cur:{k:meta['registry'][k]['value'] if k in meta['registry'] else defaults[k]
                for k in rs.parameter_keys(cur)} for cur in ('CC','NC')}
        c=rs.Constants(**meta['constants'],masses=tuple(x['mass'] for x in meta['resonances']),
                       widths=tuple(x['width'] for x in meta['resonances']))
        counts=rs.normalization_counts(p['CC'],c)
    return p,c,dict(counts=counts,charged_pion_mass=meta['charged_pion_constant'])


def predictor(family,rows,p,c,extra,table,keys):
    a,z,hit,probe,cc,index,*_=rows[0];current='NC' if cc else 'CC';dim=rows[0][11]
    spec=n.NuclearSpec(family,a,z,hit,'WQ2ctp' if dim==3 else 'WQ2ctpphi' if dim==4 else 'WQ2')
    e,w,q,ct,phi=(jnp.asarray([r[i] for r in rows]) for i in range(6,11))
    def fn(vector):
        pars={key:vector[keys.index(key)] for key in p[current]}
        if family=='MK':return full.mk_density(pars,e,w,q,ct,spec=spec,channel=index,probe=probe,
            phi=phi if dim==4 else None,constants=c,table=table,**extra)
        method=full.rs_density if family=='RS' else full.bskln_density
        return method(pars,e,w,q,spec=spec,current=current,probe=probe,hit=hit,resonance=index,
                      constants=c,table=table,**extra)
    return fn


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pilot-only',action='store_true');args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    source={**sources(),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    native=DirectCampaign(out,ROOT/'out/reference/res_nuclear_xsec',source_closure(),genie=GENIE,
        native_profile='WithPauliBlock_stationary_on_shell_complete_elementary_density_no_skip')
    source_build=json.loads((ROOT/'out/reference/res-nuclear-xsec-build-receipt.json').read_text())
    assert source_build['source_sha256']==sha(ROOT/'reference/res_nuclear_xsec.cxx')
    assert source_build['binary_sha256']==sha(ROOT/'out/reference/res_nuclear_xsec')
    signature=digest(dict(source=source,native=native.identity_hash,groups={f:groups(f) for f in ('RS','BSKLN','MK')}))
    checkpoint=out/'progress.json';saved=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature,families={})
    assert saved['signature']==signature
    for family in ('RS','BSKLN','MK'):
        collection=groups(family);rows=[r for g in collection for r in g]
        with heavy('nuclear RES density native '+family):
            data=native(family,rows,{'FermiMomentumTable':'SuSA','RFG-UseParametrization':0})
        meta=data[0];assert meta['table_name']=='SuSA' and meta['resolved_controls']=={'RFG-UseParametrization':False,'UsePauliBlockingForRES':True}
        p,c,extra=inputs(family,meta);nominal={**p['CC'],**p['NC']};keys=tuple(sorted(nominal));vector=jnp.array([nominal[k] for k in keys])
        table={int(k):jnp.asarray(v) for k,v in meta['table'].items()};reference=np.asarray([x['value'] for x in data[1:]])
        record=saved['families'].setdefault(family,dict(groups=[],checks=[]))
        atomic_json(out/(family+'-fixture.json'),dict(rows=rows,native=data,parameters=p,constants=c._asdict(),extra=extra,keys=keys))
        for start in range(0,len(collection),3):
            if len(record['groups'])>=min(start+3,len(collection)):continue
            with heavy('nuclear RES pure density '+family+f' groups{start+1}..{min(start+3,len(collection))}'):
                for i in range(start,min(start+3,len(collection))):
                    if i<len(record['groups']):continue
                    fn=predictor(family,collection[i],p,c,extra,table,keys)
                    value=np.asarray(jax.jit(fn)(vector));jac=np.asarray(jax.jit(jax.jacfwd(fn))(vector))
                    offset=sum(map(len,collection[:i]));expected=reference[offset:offset+len(value)]
                    np.testing.assert_allclose(value,expected,rtol=2e-9,atol=1e-27)
                    assert np.all(np.isfinite(jac))
                    record['groups'].append(dict(value=value.tolist(),jacobian=jac.tolist()))
                    atomic_json(checkpoint,saved);jax.clear_caches()
                    print(f'Nuclear RES {family} density/Jacobian group{i+1}/{len(collection)} passed',flush=True)
        if args.pilot_only:continue
        jac=np.concatenate([np.asarray(g['jacobian']) for g in record['groups']]);scale=np.maximum(np.abs(reference),1e-25)
        for start in range(0,len(keys),4):
            done={c['key'] for c in record['checks']}
            if all(k in done for k in keys[start:start+4]):continue
            with heavy('nuclear RES '+family+f' elementary XML{start+1}..{min(start+4,len(keys))}'):
                for index in range(start,min(start+4,len(keys))):
                    key=keys[index]
                    if key in done:continue
                    steps=[]
                    for fraction in ((5e-6,1.25e-6) if key in rs.WIDTH_KEYS else (5e-5,1.25e-5)):
                        step=fraction*max(abs(nominal[key]),1e-4);pair=[]
                        for sign in (-1,1):
                            requested=nominal[key]+sign*step
                            changed=native(family,rows,{'FermiMomentumTable':'SuSA','RFG-UseParametrization':0,key:requested})
                            changed_p,_,_=inputs(family,changed[0]);actual={**changed_p['CC'],**changed_p['NC']}
                            assert actual[key]==requested,(family,key,requested,actual[key])
                            pair.append(np.asarray([r['value'] for r in changed[1:]]))
                        fd=(pair[1]-pair[0])/(2*step);error=float(np.max(np.abs(fd-jac[:,index])/scale))
                        assert np.isfinite(error) and error<1e-4,(family,key,error)
                        steps.append(dict(step=step,maximum_scaled_error=error,native_fd=fd.tolist()))
                    record['checks'].append(dict(key=key,steps=steps,nonzero_ad_count=int(np.count_nonzero(jac[:,index]))))
                    atomic_json(checkpoint,saved)
                    print(f'Nuclear RES {family} elementary XML {key}: both steps passed',flush=True)
    atomic_json(out/('pilot-summary.json' if args.pilot_only else 'summary.json'),dict(state='passed',source_hashes=source,
        native_identity_hash=native.identity_hash,families={f:dict(points=sum(len(g['value']) for g in r['groups']),
          coordinates=len(r['checks']),maximum_scaled_error=max((s['maximum_scaled_error'] for c in r['checks'] for s in c['steps']),default=None)) for f,r in saved['families'].items()},
        pilot_only=args.pilot_only,scope='Explicit stationary C12/Ar40 weak RS/BRS/MK WithPauliBlock densities and represented elementary XML columns; nuclear table closure is separate. No nuclear convolution, integrals, or alternate BSKLN/FF configuration claim.'))


if __name__=='__main__':main()
