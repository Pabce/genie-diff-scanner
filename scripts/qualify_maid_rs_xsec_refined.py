"""Named MAID RS density XML profiles, explicit nonsmooth-coordinate exclusions.

Every native vector/AD block/coordinate is immutable and checkpointed. Changing
--max-coordinates only bounds development work; restarting resumes saved work.
"""
import argparse,json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
from validate_maid_rs_xsec import ROOT,GENIE,PROFILES
from maid_rs_density_profile import manifest,resolved,function
BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--profiles',nargs='+',choices=PROFILES,default=['DirectAS-RSOriginal'])
    ap.add_argument('--max-coordinates',type=int);args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    pilot=json.loads((BASE/'rs-density-pilot-v1/summary.json').read_text())
    assert pilot['state']=='passed_bounded_named_density_value_pilot_only'
    for path,expected in pilot['source_hashes'].items():assert sha(ROOT/path)==expected,path
    owning=GENIE/'src/Physics/Resonance/XSection'
    paths=[owning/f for f in ('MAIDRESPXSec.cxx','MAIDRESPXSec.h','MAIDHelicityAmplModelEMp.cxx',
                            'MAIDHelicityAmplModelEMn.cxx','MAIDHelicityAmpl.cxx','MAIDHelicityAmplModelEMp.h','RSHelicityAmplModelEMp.cxx','RSHelicityAmplModelEMn.cxx')]
    paths += [GENIE/'src/Framework/Interaction/KPhaseSpace.cxx',GENIE/'src/Framework/Utils/KineUtils.cxx',
              ROOT/'reference/maid_rs_xsec.cxx',ROOT/'out/reference/maid-rs-xsec-build-command.json']
    native=DirectCampaign(out,ROOT/'out/reference/maid_rs_xsec',paths,genie=GENIE,tune='G21_11m_00_000',
                         native_profile='MAID_named_RS_provider_MAIDW2_free_density_no_fallback_or_cap')
    assert native.identity_hash==pilot['native_identity_hash']
    source=dict(pilot['source_hashes']);source.update({p:sha(ROOT/p) for p in ('scripts/qualify_maid_rs_xsec_refined.py','scripts/maid_rs_density_profile.py')})
    gates=dict(value_scaled=2e-11,xml_scaled_fd=2e-5)
    fractions=(1e-4,2.5e-5)
    stencil_policy=dict(resonance_mass_width=(2.5e-5,6.25e-6),other=fractions)
    signature=digest(dict(source=source,native=native.identity_hash,profiles=args.profiles,gates=gates,fractions=fractions,stencil_policy=stencil_policy))
    cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,profiles={})
    assert saved['signature']==signature
    finished_this_run=0
    for profile in args.profiles:
        seed=json.loads((BASE/'rs-density-pilot-v1'/(profile+'-fixture.json')).read_text());meta=seed['native'][0]
        rows=[[hit,11,res,4.,w,q] for hit in (2212,2112) for res in meta['resonances']
              for w,q in ((1.55,.1),(1.55,.7))]
        rows += [[hit,11,'P33(1232)',4.,1.3,q] for hit in (2212,2112) for q in (.1,.7)]
        with heavy('MAID RS density nominal XML '+profile):data=native(profile,rows)
        assert data[0]==meta
        all_entries=manifest(meta);entries=[item for item in all_entries if item['disposition']=='regular_local']
        exclusions=[item for item in all_entries if item['disposition']!='regular_local']
        fulltheta=jnp.asarray([item['nominal'] for item in all_entries],dtype=jnp.float64)
        active=np.asarray([i for i,item in enumerate(all_entries) if item['disposition']=='regular_local'])
        theta=fulltheta[active];fullfn=function(meta,rows,data[1:],all_entries)
        fn=lambda vector:fullfn(fulltheta.at[active].set(vector))
        expected=np.asarray([row['value'] for row in data[1:]],float)
        assert np.isfinite(expected).all() and np.any(expected>0)
        scales=np.maximum(abs(expected),max(np.max(abs(expected))*1e-10,1e-18))
        flags=[(row['provider_valid'],row['valid_kinematics']) for row in data[1:]]
        record=saved['profiles'].setdefault(profile,dict(checks=[],AD_blocks=[]))
        atomic_json(out/(profile+'-fixture.json'),dict(rows=rows,native=data,manifest=all_entries,
            qualified_coordinate_candidates=entries,unqualified_coordinates=exclusions,source_hashes=source,scales=scales.tolist()))
        if 'value' not in record:
            with heavy('MAID RS density dynamic value '+profile):value=np.asarray(jax.jit(fn)(theta))
            error=float(np.max(abs(value-expected)/scales));assert np.isfinite(value).all() and error<gates['value_scaled'],error
            record.update(value=value.tolist(),value_scaled=error);atomic_json(cp,saved)
        batch=16
        tangent_fn=jax.jit(lambda vector,tangents:jax.vmap(lambda direction:jax.jvp(fn,(vector,),(direction,))[1])(tangents))
        for start in range(0,len(entries),batch):
            if any(block['start']==start for block in record['AD_blocks']):continue
            stop=min(start+batch,len(entries));tangents=np.zeros((batch,len(entries)))
            tangents[np.arange(stop-start),np.arange(start,stop)]=1
            with heavy('MAID RS density XML JVP block '+profile+' '+str(start)):
                jac=np.asarray(tangent_fn(theta,jnp.asarray(tangents)))[:stop-start].T
                assert np.isfinite(jac).all(),(profile,start)
            record['AD_blocks'].append(dict(start=start,stop=stop,jacobian=jac.tolist()));atomic_json(cp,saved)
            print('MAID RS density saved XML JVP',profile,stop,'/',len(entries),flush=True)
        jac=np.concatenate([np.asarray(block['jacobian']) for block in sorted(record['AD_blocks'],key=lambda item:item['start'])],axis=1)
        assert jac.shape==(len(rows),len(entries));jax.clear_caches()
        for col,item in enumerate(entries):
            if any(check['key']==item['key'] for check in record['checks']):continue
            if args.max_coordinates is not None and finished_this_run>=args.max_coordinates:
                print('MAID RS density bounded checkpoint stop; resume same output/profile for remaining coordinates',flush=True);return
            parameter=float(theta[col]);parameter_scale=max(abs(parameter),1e-4);checks=[]
            with heavy('MAID RS density native XML '+profile+' '+item['key']):
                selected_fractions=stencil_policy['resonance_mass_width'] if item['kind']=='resonance' and item['index'] in (0,1) else fractions
                for fraction in selected_fractions:
                    step=fraction*parameter_scale;pair=[]
                    for sign in (-1,1):
                        changed=native(profile,rows,{item['key']:parameter+sign*step})
                        assert resolved(changed[0],item)==parameter+sign*step,(profile,item)
                        assert [(row['provider_valid'],row['valid_kinematics']) for row in changed[1:]]==flags,(profile,item,'support topology changed')
                        pair.append(np.asarray([row['value'] for row in changed[1:]],float))
                    fd=(pair[1]-pair[0])/(2*step);error=float(np.max(abs(fd-jac[:,col])*parameter_scale/scales))
                    check=dict(step=step,scaled_error=error,native_fd=fd.tolist())
                    atomic_json(out/'latest-fd.json',dict(profile=profile,key=item['key'],result=check))
                    assert np.isfinite(error) and error<gates['xml_scaled_fd'],(profile,item['key'],error)
                    checks.append(check)
            record['checks'].append(dict(key=item['key'],steps=checks,nonzero_ad_count=int(np.count_nonzero(jac[:,col]))));atomic_json(cp,saved)
            finished_this_run+=1;print('MAID RS density saved XML FD',profile,len(record['checks']),'/',len(entries),item['key'],flush=True)
        record['excluded_coordinates']=[dict(key=item['key'],disposition=item['disposition']) for item in exclusions]
        atomic_json(cp,saved)
    atomic_json(out/'summary.json',dict(state='passed_named_density_regular_XML_columns_with_explicit_exclusions',
        source_hashes=source,native_identity_hash=native.identity_hash,gates=gates,fractions=fractions,stencil_policy=stencil_policy,
        profiles={profile:dict(represented_coordinates=92,regular_coordinates=len(record['checks']),
            maximum_scaled_fd=max(step['scaled_error'] for check in record['checks'] for step in check['steps']),
            excluded_coordinates=record['excluded_coordinates'],local_zero_columns=[check['key'] for check in record['checks'] if check['nonzero_ad_count']==0])
            for profile,record in saved['profiles'].items()},scope='Stationary free p/n E4 electron density on listed interior WQ2 points. Regular selected XML partials only; source-inactive controls explicit and zero partial-width branch ties unqualified. No total, moving support, mass/energy or full-family qualification.'))


if __name__=='__main__':main()
