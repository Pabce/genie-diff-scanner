"""Conditional native XML derivative bridge for named MAID UseRSFallback.

Parent native stencils are reusable only on the exact same rows, provider
registries and unchanged dispatch cell. The fallback namespace gets fresh
owning native stencils. No branch availability derivative is manufactured.
"""
import argparse,json,math,time,gzip
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.models import res_rs_em,res_weak
from genie_diff_scanner.inventory.native import atomic_json
from direct_native_campaign import DirectCampaign,sha,digest
from res_mk_validation_lock import heavy
from maid_fallback_profile import manifest,resolved,function
from qualify_res_rs_em import mesh
from validate_maid_fallback import ROOT,GENIE,SOURCES,inputs
BASE=ROOT/'audit/full-port-execution-2026-10-31/maid'


def dispatch(meta,rows):
    return np.array([r['valid_kinematics'] and r['q2']>0 and (not meta['options']['use_join'] or r['w']<meta['parameters']['Wcut']) and not r['provider_valid'] for r in rows])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    parent_dir=BASE/'density-xml-default-v2';parent_seal_dir=BASE/'default-density-seal-v1';parent_seal=json.loads((parent_seal_dir/'seal.json').read_text())
    assert parent_seal['coordinates']==380 and parent_seal['two_step_checks']==760
    for path,expected_hash in parent_seal['files'].items():assert sha(path)==expected_hash,path
    parent_fixture=json.loads((parent_seal_dir/'XML-fixture.json').read_text());assert parent_fixture==json.loads((parent_dir/'Default-fixture.json').read_text());rows=parent_fixture['rows'];parent=parent_fixture['native'];pmeta=parent[0]
    for path,expected in parent_fixture['source_hashes'].items():assert sha(ROOT/path)==expected,path
    seed_dir=BASE/'fallback-composition-pilot-v1';old=json.loads((seed_dir/'identity.json').read_text());binary=ROOT/'out/reference/maid_fallback';native=DirectCampaign(out,binary,[Path(p) for p in old['files'] if p!=str(binary)],genie=GENIE,tune=old['tune'],native_profile=old['native_profile']);assert native.identity_hash==digest(old)
    source={p:sha(ROOT/p) for p in SOURCES+('scripts/maid_fallback_profile.py','scripts/maid_density_profile.py','scripts/qualify_maid_fallback_v2.py','scripts/qualify_res_rs_em.py')};gates=dict(value=3e-11,parent_AD_bridge=2e-12,native_fd=2e-5);signature=digest(dict(sources=source,native=native.identity_hash,parent_fixture=sha(parent_dir/'Default-fixture.json'),gates=gates,rows=rows));cp=out/'progress.json';saved=json.loads(cp.read_text()) if cp.exists() else dict(signature=signature,AD_blocks=[],fallback_checks=[]);assert saved['signature']==signature
    with heavy('MAID fallback exact-grid owning nominal'):data=native('UseRSFallback',rows)
    meta=data[0];c,counts=inputs(meta)
    for key in ('parameters','options','resonances','proton','neutron','alpha','proton_mass','neutron_mass','photon_test','small_number','q2_min'):assert meta[key]==pmeta[key],key
    assert meta['options']['route']=='DirectAS'
    flags=[(r['provider_valid'],r['valid_kinematics']) for r in data[1:]];assert flags==[(r['provider_valid'],r['valid_kinematics']) for r in parent[1:]]
    branch=dispatch(meta,data[1:]);assert np.count_nonzero(branch)==12
    expected=np.array([r['value'] for r in data[1:]]);ordinary=np.array([r['value'] for r in parent[1:]]);np.testing.assert_array_equal(expected[~branch],ordinary[~branch]);np.testing.assert_array_equal(expected[branch],np.array([r['fallback_value'] for r in data[1:]])[branch])
    entries_all=manifest(meta);entries=[r for r in entries_all if r['disposition']=='regular_local'];assert len(entries)==393
    original_fixture=json.loads((BASE/'fallback-xml-v1/fixture.json').read_text());assert entries_all==original_fixture['manifest'] and entries==original_fixture['regular'] and rows==original_fixture['rows'] and data==original_fixture['native']
    theta=jnp.asarray([r['nominal'] for r in entries],dtype=jnp.float64);fn=function(meta,rows,data[1:],entries);scale=np.maximum(abs(expected),max(np.max(abs(expected))*1e-10,1e-18))
    atomic_json(out/'fixture.json',dict(rows=rows,native=data,manifest=entries_all,regular=entries,dispatch=branch.tolist(),scales=scale.tolist(),source_hashes=source,counts=counts,parent_fixture_sha256=sha(parent_dir/'Default-fixture.json')))
    if 'value' not in saved:
        with heavy('MAID fallback full-namespace value'):value=np.asarray(jax.jit(fn)(theta));err=float(max(abs(value-expected)/scale));assert err<gates['value'],err
        saved.update(value=value.tolist(),value_scaled=err);atomic_json(cp,saved)
    batch=8;tangent_fn=jax.jit(lambda v,t:jax.vmap(lambda d:jax.jvp(fn,(v,),(d,))[1])(t))
    for start in range(0,len(entries),batch):
        if any(b['start']==start for b in saved['AD_blocks']):continue
        stop=min(start+batch,len(entries));t=np.zeros((batch,len(entries)));t[np.arange(stop-start),np.arange(start,stop)]=1
        with heavy('MAID fallback all393 XML JVP '+str(start)):jac=np.asarray(tangent_fn(theta,jnp.asarray(t)))[:stop-start].T;assert np.isfinite(jac).all(),start
        saved['AD_blocks'].append(dict(start=start,stop=stop,jacobian=jac.tolist()));atomic_json(cp,saved);print('MAID fallback XML JVP saved',stop,'/393',flush=True)
    jac=np.concatenate([np.array(b['jacobian']) for b in sorted(saved['AD_blocks'],key=lambda b:b['start'])],axis=1);jax.clear_caches()
    parent_progress=json.loads((parent_seal_dir/'XML-record.json').read_text());assert parent_progress==json.loads((parent_dir/'progress.json').read_text())['profiles']['Default']
    parent_entries=parent_fixture['qualified_coordinate_candidates'];assert len(parent_entries)==380 and len({r['key'] for r in parent_entries})==380
    parent_by_key={r['key']:(i,r) for i,r in enumerate(parent_entries)};assert set(parent_by_key)=={r['key'] for r in entries[:380]}
    parent_order=[]
    for item in entries[:380]:
        index,parent_item=parent_by_key[item['key']];assert parent_item==item;parent_order.append(index)
    pjac=np.concatenate([np.array(b['jacobian']) for b in sorted(parent_progress['AD_blocks'],key=lambda b:b['start'])],axis=1);assert pjac.shape==(len(rows),380);pjac=pjac[:,parent_order]
    parameter_scales=np.maximum(abs(np.array(theta)),1e-4);wanted=np.where(branch[:,None],0.,pjac);bridge=float(np.max(abs(jac[:,:380]-wanted)*parameter_scales[:380]/scale[:,None]));assert bridge<gates['parent_AD_bridge'],bridge
    atomic_json(out/'parent-AD-source.json',dict(AD_blocks=parent_progress['AD_blocks'],value=parent_progress['value']))
    atomic_json(out/'parent-AD-bridge.json',dict(max_scaled=bridge,parent_columns=380,exact_rows=True,dispatch_rows=int(branch.sum()),parent_AD_source_sha256=sha(out/'parent-AD-source.json'),parent_seal_sha256=sha(parent_seal_dir/'seal.json'),parent_fixture_sha256=sha(parent_seal_dir/'XML-fixture.json'),parent_record_sha256=sha(parent_seal_dir/'XML-record.json'),parent_column_indices=parent_order,alignment='Exact unique namespace key plus full manifest-item equality; parent archived order differs from native registry order.'))
    for col in range(380,len(entries)):
        item=entries[col];key=item['key']
        if any(r['key']==key for r in saved['fallback_checks']):continue
        value=float(theta[col]);ps=parameter_scales[col];fractions=(1e-6,2.5e-7) if item['name'] in res_weak.WIDTH_KEYS else (1e-4,2.5e-5);checks=[]
        with heavy('MAID fallback owning native XML '+key):
            for fraction in fractions:
                step=fraction*ps;pair=[]
                for sign in (-1,1):
                    changed=native('UseRSFallback',rows,{key:value+sign*step});assert resolved(changed[0],item)==value+sign*step;assert [(r['provider_valid'],r['valid_kinematics']) for r in changed[1:]]==flags;np.testing.assert_array_equal(dispatch(changed[0],changed[1:]),branch)
                    assert res_weak.normalization_counts(changed[0]['fallback']['parameters'],c)==counts;assert mesh(changed[0]['fallback']['parameters'],c,counts)==mesh(meta['fallback']['parameters'],c,counts);pair.append(np.array([r['value'] for r in changed[1:]]))
                fd=(pair[1]-pair[0])/(2*step);err=float(max(abs(fd-jac[:,col])*ps/scale));check=dict(step=step,scaled_error=err,native_fd=fd.tolist());atomic_json(out/'latest.json',dict(key=key,check=check));assert err<gates['native_fd'],(key,err);checks.append(check)
        saved['fallback_checks'].append(dict(key=key,steps=checks));atomic_json(cp,saved);print('MAID fallback owning XML saved',len(saved['fallback_checks']),'/13',key,flush=True)
    # Scientific work is checkpointed before waiting for the independent
    # parent's final native stencil certificate; no shared lock while waiting.
    while not (parent_dir/'summary.json').exists():print('MAID fallback bridge waits for parent380 native stencil completion; own393 AD/13 native columns saved',flush=True);time.sleep(30)
    summary=json.loads((parent_dir/'summary.json').read_text());assert summary['profiles']['Default']['regular_coordinates']==380
    for path,h in summary['source_hashes'].items():assert sha(ROOT/path)==h,path
    parent_progress=json.loads((parent_seal_dir/'XML-record.json').read_text());assert parent_progress==json.loads((parent_dir/'progress.json').read_text())['profiles']['Default'];parent_checks=[];pid=json.loads((parent_dir/'identity.json').read_text());images={};parent_receipts={}
    for path,h in pid['files'].items():assert sha(path)==h,path
    for col,item in enumerate(entries[:380]):
        source_check=next(r for r in parent_progress['checks'] if r['key']==item['key']);checks=[]
        for s in source_check['steps']:
            pair=[]
            for sign in (-1,1):
                changed_value=float(theta[col])+sign*s['step'];request=dict(identity=digest(pid),model='Default',rows=rows,overrides={item['key']:changed_value});key=digest(request);receipt_path=parent_dir/'cache'/(key+'.json');receipt=json.loads(receipt_path.read_text());assert receipt['request']==request;archive=receipt_path.with_suffix('.json.gz');assert sha(archive)==receipt['output_sha256'];changed=json.loads(gzip.decompress(archive.read_bytes()));assert resolved(changed[0],item)==changed_value
                assert [(r['provider_valid'],r['valid_kinematics']) for r in changed[1:]]==flags;np.testing.assert_array_equal(dispatch(changed[0],changed[1:]),branch);pair.append(np.array([r['value'] for r in changed[1:]]));images.update(receipt['loaded_image_hashes']);parent_receipts[str(receipt_path)]=sha(receipt_path)
            unmasked=(pair[1]-pair[0])/(2*s['step']);np.testing.assert_array_equal(unmasked,s['native_fd']);fd=np.where(branch,0.,unmasked);err=float(max(abs(fd-jac[:,col])*parameter_scales[col]/scale));assert err<gates['native_fd'],(item['key'],err);checks.append(dict(step=s['step'],scaled_error=err,native_fd=fd.tolist()))
        parent_checks.append(dict(key=item['key'],steps=checks))
        if (col+1)%32==0:print('MAID fallback verified parent native vectors',col+1,'/380',flush=True)
    for path,h in images.items():assert sha(path)==h,path
    atomic_json(out/'parent-native-bridge.json',dict(parent_summary_sha256=sha(parent_dir/'summary.json'),parent_progress_sha256=sha(parent_dir/'progress.json'),checks=parent_checks,parent_receipts=parent_receipts,loaded_images=images,contract='Exact owning-source conditional parent branch, identical provider registries and kinematic rows; independently rechecked provider/support/dispatch flags at every saved stencil. Missing-provider branches have zero parent partials in the explicitly regular local cell.'))
    atomic_json(out/'summary.json',dict(state='passed_named_UseRSFallback_regular_XML_bridge',source_hashes=source,native_identity_hash=native.identity_hash,points=len(rows),represented_coordinates=441,regular_coordinates=393,excluded_coordinates=[r for r in entries_all if r['disposition']!='regular_local'],parent_AD_bridge=bridge,maximum_scaled_fd=max(s['scaled_error'] for r in parent_checks+saved['fallback_checks'] for s in r['steps']),gates=gates,parent_native_coordinates=380,fresh_owning_fallback_coordinates=13,steps_per_coordinate=2,scope='Exact E4 free p/n electron 56-point WQ2 grid, ordinary Default providers and named UseRSFallback MAIDW2/no-native-cap. Independent conditional source/native parent bridge and fresh owning fallback stencils; availability boundaries, energy/moving support/integrals remain unqualified.'))
if __name__=='__main__':main()
